"""LangGraph agent for the Zenmart support assistant.

Flow: retrieve (top 4 chunks) -> grade (LLM relevance check) -> generate
(LLM answer) or rewrite (better query, max 2) -> retrieve again, or
fallback (no LLM). Built on app/retrieve.py and the Groq SDK.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, TypedDict

import groq
from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph

from retrieve import search

MODEL = "openai/gpt-oss-120b"
TOP_K = 4
MAX_REWRITES = 2
FALLBACK_ANSWER = (
    "I could not find this in Zenmart's documents. "
    "Please contact Zenmart support for help."
)


class AgentError(RuntimeError):
    """Fatal agent error; the exact message is safe to show (no secrets)."""


_client: groq.Groq | None = None


def _get_client() -> groq.Groq:
    global _client
    if _client is None:
        load_dotenv()
        key = os.environ.get("GROQ_API_KEY")
        if not key:
            raise AgentError("GROQ_API_KEY is not set in the project .env file")
        _client = groq.Groq(api_key=key)
    return _client


def llm(messages: list[dict], json_mode: bool = False) -> str:
    """One Groq chat completion. Retries 429 at most 2 times with 10s waits.

    Stops immediately on model-not-found / decommissioned errors.
    """
    client = _get_client()
    kwargs: dict[str, Any] = {"model": MODEL, "messages": messages, "temperature": 0}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    last_error = ""
    for attempt in range(3):  # initial call + up to 2 retries
        try:
            response = client.chat.completions.create(**kwargs)
        except groq.RateLimitError as exc:
            last_error = f"429 rate limit: {exc}"
            if attempt >= 2:
                raise AgentError(
                    f"Groq 429 rate limit persisted after 2 retries (10s waits). Last error: {last_error}"
                )
            time.sleep(10)
            continue
        except groq.NotFoundError as exc:
            raise AgentError(
                f"model {MODEL} not found on Groq: {exc} — stopping, not guessing other models"
            )
        except groq.APIStatusError as exc:
            text = str(getattr(exc, "message", "") or exc)
            lowered = text.lower()
            if "decommissioned" in lowered or "model_not_found" in lowered or "does not exist" in lowered:
                raise AgentError(
                    f"model {MODEL} unavailable: {text} — stopping, not guessing other models"
                )
            raise
        return response.choices[0].message.content or ""
    raise AgentError(f"LLM call failed: {last_error}")


def parse_json(text: str) -> Any:
    """Parse JSON from an LLM reply, tolerating markdown fences."""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


class AgentState(TypedDict, total=False):
    question: str
    query: str
    queries_used: list[str]
    rewrites: int
    chunks: list[dict]
    verdicts: list[list[dict]]
    relevant: list[dict]
    answer: str
    sources: list[str]
    trace: list[str]
    llm_calls: int


def retrieve_node(state: AgentState) -> dict:
    query = state.get("query") or state["question"]
    hits = search(query, top_k=TOP_K)
    chunks = [
        {
            "source": h["source"],
            "chunk_index": h["chunk_index"],
            "content": h["content"],
            "similarity": h["similarity"],
        }
        for h in hits
    ]
    return {"chunks": chunks, "trace": state["trace"] + ["retrieve"]}


def grade_node(state: AgentState) -> dict:
    query = state.get("query") or state["question"]
    chunks = state["chunks"]
    listing = "\n\n".join(
        f"Chunk {i} (source: {c['source']}, chunk_index: {c['chunk_index']}):\n{c['content'][:600]}"
        for i, c in enumerate(chunks)
    )
    messages = [
        {
            "role": "system",
            "content": (
                "You grade retrieved Zenmart support-document chunks for relevance. "
                "A chunk is relevant only if it could actually help answer the question. "
                "Reply with ONLY strict JSON, no markdown, exactly this shape: "
                '{"results": [{"index": 0, "relevant": "yes"}, ...]} with one entry per chunk; '
                'relevant is "yes" or "no".'
            ),
        },
        {"role": "user", "content": f"Question: {query}\n\n{listing}"},
    ]
    text = llm(messages, json_mode=True)
    parsed: dict[int, str] = {}
    try:
        data = parse_json(text)
        for item in data.get("results", []):
            parsed[int(item["index"])] = (
                "yes" if str(item.get("relevant", "no")).strip().lower() == "yes" else "no"
            )
    except Exception:
        parsed = {}
    attempt = [
        {"source": c["source"], "chunk_index": c["chunk_index"], "relevant": parsed.get(i, "no")}
        for i, c in enumerate(chunks)
    ]
    relevant = [c for i, c in enumerate(chunks) if parsed.get(i) == "yes"]
    return {
        "verdicts": state["verdicts"] + [attempt],
        "relevant": relevant,
        "llm_calls": state["llm_calls"] + 1,
        "trace": state["trace"] + ["grade"],
    }


def route_after_grade(state: AgentState) -> str:
    if state["relevant"]:
        return "generate"
    if state["rewrites"] < MAX_REWRITES:
        return "rewrite"
    return "fallback"


def rewrite_node(state: AgentState) -> dict:
    messages = [
        {
            "role": "system",
            "content": (
                "You rewrite user questions into better keyword search queries for the "
                "Zenmart support knowledge base. Return ONLY the rewritten query text, "
                "nothing else, no quotes."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Original question: {state['question']}\n"
                "Rewrite it into a short search query likely to match the right policy document."
            ),
        },
    ]
    new_query = llm(messages).strip().strip('"').strip()
    return {
        "query": new_query,
        "queries_used": state["queries_used"] + [new_query],
        "rewrites": state["rewrites"] + 1,
        "llm_calls": state["llm_calls"] + 1,
        "trace": state["trace"] + ["rewrite"],
    }


def generate_node(state: AgentState) -> dict:
    relevant = state["relevant"]
    context = "\n\n".join(
        f"[{c['source']} chunk {c['chunk_index']}]\n{c['content'][:800]}" for c in relevant
    )
    messages = [
        {
            "role": "system",
            "content": (
                "You are Zenmart's support assistant. Answer ONLY from the provided document "
                "excerpts, in 1 to 3 sentences, then end with a final line "
                "'Sources: <comma-separated document names you used>'. "
                "If the excerpts do not contain the answer, reply with exactly: "
                "I could not find this in Zenmart's documents. Please contact Zenmart support for help."
            ),
        },
        {
            "role": "user",
            "content": f"Question: {state.get('query') or state['question']}\n\nExcerpts:\n{context}",
        },
    ]
    text = llm(messages).strip()
    sources = sorted({c["source"] for c in relevant})
    return {
        "answer": text,
        "sources": sources,
        "llm_calls": state["llm_calls"] + 1,
        "trace": state["trace"] + ["generate"],
    }


def fallback_node(state: AgentState) -> dict:
    return {"answer": FALLBACK_ANSWER, "sources": [], "trace": state["trace"] + ["fallback"]}


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade", grade_node)
    graph.add_node("rewrite", rewrite_node)
    graph.add_node("generate", generate_node)
    graph.add_node("fallback", fallback_node)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges(
        "grade",
        route_after_grade,
        {"generate": "generate", "rewrite": "rewrite", "fallback": "fallback"},
    )
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("generate", END)
    graph.add_edge("fallback", END)
    return graph.compile()


@dataclass
class AgentResult:
    final_answer: str
    sources: list[str]
    trace: list[str]
    queries_used: list[str]
    grade_verdicts: list[list[dict]]
    llm_call_count: int
    elapsed_seconds: float


def run_agent(question: str) -> AgentResult:
    """Run one question through the graph and return the full result object."""
    started = time.perf_counter()
    state = build_graph().invoke(
        {
            "question": question,
            "query": question,
            "queries_used": [question],
            "rewrites": 0,
            "verdicts": [],
            "trace": [],
            "llm_calls": 0,
        }
    )
    return AgentResult(
        final_answer=state["answer"],
        sources=state.get("sources", []),
        trace=state["trace"],
        queries_used=state["queries_used"],
        grade_verdicts=state["verdicts"],
        llm_call_count=state["llm_calls"],
        elapsed_seconds=time.perf_counter() - started,
    )
