"""Streamlit chat UI for the Zenmart support assistant.

Calls the FastAPI backend (app/api.py). The API URL comes from the API_URL
environment variable and defaults to http://127.0.0.1:8010.
"""

from __future__ import annotations

import os

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8010").rstrip("/")

TRY_ANSWERABLE = [
    "How many days do I have to return an item?",
    "What is the standard shipping fee?",
    "What happens after too many failed login attempts?",
    "How long is the warranty on Zenmart brand products?",
    "I want my money back, what do I do?",
]
TRY_NOT_FOUND = [
    "Can I pay with a gift card?",
    "How do I earn loyalty points?",
    "Do you charge customs duties on international orders?",
]

st.set_page_config(
    page_title="Zenmart Support Assistant",
    page_icon=":material/support_agent:",
    layout="centered",
)

if "messages" not in st.session_state:
    st.session_state.messages = []


def api_health() -> dict | None:
    try:
        response = httpx.get(f"{API_URL}/health", timeout=5)
        if response.status_code == 200:
            return response.json()
    except httpx.HTTPError:
        pass
    return None


def build_timeline(data: dict) -> list[str]:
    """Turn the agent trace into a plain-English step timeline."""
    steps: list[str] = []
    trace = data.get("trace", [])
    verdicts = data.get("grade_verdicts", [])
    queries = data.get("queries_used", [])
    if trace == ["smalltalk"]:
        return ["Recognised a greeting or thank-you, so no document search was needed"]
    grade_i = 0
    query_i = 1
    for node in trace:
        if node == "retrieve":
            steps.append("Searched documents")
        elif node == "grade":
            if grade_i < len(verdicts):
                attempt = verdicts[grade_i]
                relevant = sum(1 for v in attempt if v.get("relevant") == "yes")
                steps.append(f"Graded {len(attempt)} chunks and {relevant} were relevant")
                grade_i += 1
        elif node == "rewrite":
            if query_i < len(queries):
                steps.append(f'Rewrote the search query to "{queries[query_i]}"')
                query_i += 1
        elif node == "generate":
            steps.append("Wrote the answer")
        elif node == "verify":
            if data.get("verify_verdict") == "yes":
                steps.append("Checked the answer against the sources")
            else:
                steps.append("Checked the answer against the sources and found unsupported claims")
        elif node == "regenerate":
            steps.append("Removed the unsupported claims and wrote the answer again")
        elif node == "fallback":
            steps.append("Could not find support so used the fallback")
    return steps


def render_assistant(data: dict) -> None:
    smalltalk = data.get("trace") == ["smalltalk"]
    if data.get("is_fallback"):
        st.info(data["answer"], title="Not found in documents")
    else:
        st.markdown(data["answer"])
    if data.get("sources") and not smalltalk:
        with st.container(horizontal=True):
            for source in data["sources"]:
                st.badge(source, color="primary")
    with st.expander("How the agent answered", expanded=False):
        for i, step in enumerate(build_timeline(data), 1):
            st.markdown(f"{i}. {step}")
        st.markdown("**Queries used**")
        for query in data.get("queries_used", []):
            st.markdown(f"- {query}")
        rows = [
            {
                "Source": verdict["source"],
                "Chunk number": verdict["chunk_index"],
                "Relevant": verdict["relevant"],
            }
            for attempt in data.get("grade_verdicts", [])
            for verdict in attempt
        ]
        if rows:
            st.table(rows)
        rewrites = max(len(data.get("queries_used", [])) - 1, 0)
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("LLM calls", data.get("llm_call_count", 0))
        col2.metric("Seconds", f"{data.get('elapsed_seconds', 0):.1f}")
        col3.metric("Rewrites", rewrites)
        col4.metric("Regenerations", data.get("regeneration_count", 0))


def show_error(message: str) -> None:
    """Show an error and keep it in the chat history so it survives reruns."""
    st.error(message)
    st.session_state.messages.append({"role": "assistant", "error": message})


def ask(question: str) -> None:
    st.session_state.messages.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching Zenmart documents..."):
            try:
                response = httpx.post(
                    f"{API_URL}/ask", json={"question": question}, timeout=120
                )
            except httpx.HTTPError:
                show_error(
                    "Could not reach the Zenmart assistant service. "
                    "Please start the API with start.bat and try again."
                )
                return
        if response.status_code == 422:
            show_error("Please type a question of at least 2 characters.")
            return
        if response.status_code != 200:
            show_error(
                "The assistant could not answer right now. Please try again in a moment."
            )
            return
        data = response.json()
        render_assistant(data)
        st.session_state.messages.append({"role": "assistant", **data})


with st.sidebar:
    st.header("Zenmart Support Assistant")
    st.markdown(
        "1. **Retrieve** — the top 4 matching document chunks come from Postgres with pgvector.\n"
        "2. **Grade** — an LLM marks each chunk relevant or not relevant.\n"
        "3. **Rewrite if needed** — if nothing is relevant, the question is rewritten and searched again, up to twice.\n"
        "4. **Answer and verify** — an LLM writes the answer from the relevant chunks only, then a checker confirms every fact; otherwise the agent falls back."
    )
    st.subheader("Try these")
    st.caption("Should get an answer")
    for question in TRY_ANSWERABLE:
        if st.button(question, key=f"try_{question[:24]}"):
            st.session_state.pending_question = question
    st.caption("Should come back not found")
    for question in TRY_NOT_FOUND:
        if st.button(question, key=f"try_{question[:24]}"):
            st.session_state.pending_question = question
    health = api_health()
    if health:
        st.success(
            f"API Online — {health.get('chunks', '?')} chunks in "
            f"{health.get('documents', '?')} documents"
        )
    else:
        st.error("API Offline — start it with start.bat (port 8010)")
    if st.button("Clear chat", key="clear_chat"):
        st.session_state.messages = []
        st.rerun()

st.title("Zenmart Support Assistant")
st.caption("Answers grounded in Zenmart's policy documents, with sources.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            if message.get("error"):
                st.error(message["error"])
            else:
                render_assistant(message)
        else:
            st.markdown(message["text"])

pending_question = st.session_state.pop("pending_question", None)
if pending_question:
    ask(pending_question)

prompt = st.chat_input("Ask a question about Zenmart policies")
if prompt:
    ask(prompt)

st.caption("Built with LangGraph, Groq, Gemini embeddings and pgvector")
