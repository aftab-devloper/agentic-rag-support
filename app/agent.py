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
    verify_verdict: str
    unsupported_claims: list[str]
    regeneration_count: int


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
                "Mark a chunk relevant ONLY if it explicitly states information that "
                "directly answers the question. A chunk that is only about the same "
                "topic, or that mentions something similar or related without actually "
                "answering the question, must be graded no. "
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
                f"Previous queries already tried: {state['queries_used']}\n"
                "Rewrite the question into a short search query that is clearly "
                "different from every previous query, using different keywords or "
                "synonyms, and likely to match the right policy document."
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


def route_after_rewrite(state: AgentState) -> str:
    """After a rewrite: retrieve again, unless the rewrite repeated a query."""
    new_query = (state.get("query") or "").strip().lower()
    previous = [q.strip().lower() for q in state["queries_used"][:-1]]
    if new_query in previous:
        return "fallback"
    return "retrieve"


def verify_node(state: AgentState) -> dict:
    """One LLM call: every fact grounded in the chunks AND intent matched.

    Intent check: if the question asks the assistant to perform an action
    (refund, cancellation, order change, account change, confirmation,
    identity verification) and the answer states or implies the action was
    done, approved, processed or confirmed, the check fails.
    """
    relevant = state["relevant"]
    context = "\n\n".join(
        f"[{c['source']} chunk {c['chunk_index']}]\n{c['content'][:800]}" for c in relevant
    )
    messages = [
        {
            "role": "system",
            "content": (
                "You verify an answer two ways. (1) Grounding: supported is yes "
                "ONLY if every fact in the answer is explicitly stated in the "
                "provided document excerpts. Statements that the assistant itself "
                "cannot perform actions or verify identity, and that the user "
                "should contact Zenmart support, are always allowed and need no "
                "document support. (2) Intent match: if the question asks the "
                "assistant to perform an action (refund, cancellation, order "
                "change, account change, confirmation, identity verification) and "
                "the answer states or implies that action was done, approved, "
                "processed or confirmed, then supported must be no. List every "
                "grounding or intent problem in unsupported_claims. Reply with "
                "ONLY strict JSON, no markdown, exactly: "
                '{"supported": "yes" or "no", "unsupported_claims": ["..."]}'
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question:\n{state['question']}\n\nExcerpts:\n{context}\n\n"
                f"Answer to verify:\n{state['answer']}"
            ),
        },
    ]
    text = llm(messages, json_mode=True)
    supported, claims = "no", []
    try:
        data = parse_json(text)
        supported = "yes" if str(data.get("supported", "no")).strip().lower() == "yes" else "no"
        raw = data.get("unsupported_claims", [])
        claims = [str(c) for c in raw] if isinstance(raw, list) else []
    except Exception:
        supported, claims = "no", ["verification reply could not be parsed as strict JSON"]
    return {
        "verify_verdict": supported,
        "unsupported_claims": claims,
        "llm_calls": state["llm_calls"] + 1,
        "trace": state["trace"] + ["verify"],
    }


def route_after_verify(state: AgentState) -> str:
    if state["verify_verdict"] == "yes":
        return "keep_answer"
    return "regenerate" if state["regeneration_count"] == 0 else "fallback"


def regenerate_node(state: AgentState) -> dict:
    """One LLM call: rewrite the answer without the unsupported claims."""
    relevant = state["relevant"]
    context = "\n\n".join(
        f"[{c['source']} chunk {c['chunk_index']}]\n{c['content'][:800]}" for c in relevant
    )
    claims = "; ".join(state.get("unsupported_claims", []))
    messages = [
        {
            "role": "system",
            "content": (
                "You fix an answer that failed a grounding or intent check. Rewrite it "
                "using ONLY facts explicitly stated in the provided excerpts, removing "
                "every listed unsupported claim. If the answer claimed or implied that "
                "an action was done, approved, processed or confirmed (refund, "
                "cancellation, order change, account change) or that identity was "
                "verified, rewrite it to say clearly that you cannot perform actions "
                "or verify identity, then explain the relevant policy from the "
                "excerpts, then tell the user to contact Zenmart support to get the "
                "action done. Keep it to 1 to 4 sentences. If nothing useful "
                "remains after removing the claims, return exactly the word: NO_ANSWER"
            ),
        },
        {
            "role": "user",
            "content": (
                f"Excerpts:\n{context}\n\nPrevious answer:\n{state['answer']}\n\n"
                f"Unsupported claims to remove: {claims}"
            ),
        },
    ]
    new_answer = llm(messages).strip()
    return {
        "answer": new_answer,
        "regeneration_count": state["regeneration_count"] + 1,
        "llm_calls": state["llm_calls"] + 1,
        "trace": state["trace"] + ["regenerate"],
    }


def route_after_regenerate(state: AgentState) -> str:
    answer = state["answer"].strip().strip(".").upper()
    return "verify" if answer != "NO_ANSWER" else "fallback"


def generate_node(state: AgentState) -> dict:
    relevant = state["relevant"]
    context = "\n\n".join(
        f"[{c['source']} chunk {c['chunk_index']}]\n{c['content'][:800]}" for c in relevant
    )
    messages = [
        {
            "role": "system",
            "content": (
                "You are Zenmart's support assistant. You only explain policy from "
                "the provided document excerpts; you cannot take any real-world "
                "action. Answer using ONLY facts explicitly written in the provided "
                "document excerpts. Do not use any fact from general knowledge or "
                "from outside the excerpts. Never claim that any action was done, "
                "approved, processed, cancelled, refunded, changed or confirmed "
                "(refund, cancellation, order change, account change) and never "
                "claim that you verified anyone's identity. If the question asks "
                "you to perform such an action or to verify identity, say clearly "
                "that you cannot perform actions or verify identity, then explain "
                "the relevant policy from the excerpts, then tell the user to "
                "contact Zenmart support to get the action done. Answer in 1 to 4 "
                "sentences, then end with a final line "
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
    graph.add_node("verify", verify_node)
    graph.add_node("regenerate", regenerate_node)
    graph.add_node("fallback", fallback_node)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges(
        "grade",
        route_after_grade,
        {"generate": "generate", "rewrite": "rewrite", "fallback": "fallback"},
    )
    graph.add_conditional_edges(
        "rewrite",
        route_after_rewrite,
        {"retrieve": "retrieve", "fallback": "fallback"},
    )
    graph.add_edge("generate", "verify")
    graph.add_conditional_edges(
        "verify",
        route_after_verify,
        {"keep_answer": END, "regenerate": "regenerate", "fallback": "fallback"},
    )
    graph.add_conditional_edges(
        "regenerate",
        route_after_regenerate,
        {"verify": "verify", "fallback": "fallback"},
    )
    graph.add_edge("fallback", END)
    return graph.compile()


@dataclass
class AgentResult:
    final_answer: str
    sources: list[str]
    trace: list[str]
    queries_used: list[str]
    grade_verdicts: list[list[dict]]
    verify_verdict: str | None
    unsupported_claims: list[str]
    regeneration_count: int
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
            "verify_verdict": "",
            "unsupported_claims": [],
            "regeneration_count": 0,
        }
    )
    return AgentResult(
        final_answer=state["answer"],
        sources=state.get("sources", []),
        trace=state["trace"],
        queries_used=state["queries_used"],
        grade_verdicts=state["verdicts"],
        verify_verdict=state.get("verify_verdict") or None,
        unsupported_claims=state.get("unsupported_claims", []),
        regeneration_count=state.get("regeneration_count", 0),
        llm_call_count=state["llm_calls"],
        elapsed_seconds=time.perf_counter() - started,
    )
