"""FastAPI backend for the Zenmart support assistant.

GET /health returns service status plus chunk and document counts from the
pgvector store. POST /ask runs the LangGraph agent on a question. Internal
errors return a generic message with no stack trace and no secret values.
"""

from __future__ import annotations

import os

import psycopg
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, field_validator

from agent import run_agent

load_dotenv()

DB_NAME = "agentic_rag"
CONN_KW = dict(host="127.0.0.1", port=5432, user="postgres", sslmode="require")

GREETINGS = {
    "hi",
    "hello",
    "hey",
    "salam",
    "assalamualaikum",
    "good morning",
    "good evening",
}
THANKS = {"thanks", "thank you", "thx", "shukriya"}
GOODBYES = {"bye", "goodbye", "see you"}

GREETING_REPLY = (
    "Hi! I can answer questions about Zenmart's shipping, returns and refunds, "
    "payments, warranty and repairs, account security, and order tracking. "
    "What would you like to know?"
)
THANKS_REPLY = "You're welcome! Ask me anything else about Zenmart policies."
GOODBYE_REPLY = "Goodbye! Come back any time you have a question about Zenmart."

app = FastAPI(title="Zenmart Support API")


def strip_sources(text: str) -> str:
    """Remove the trailing 'Sources: ...' block the agent appends to answers."""
    marker = "Sources:"
    index = text.rfind(marker)
    if index == -1:
        return text.strip()
    return text[:index].strip()


def smalltalk_reply(question: str) -> str | None:
    """Return a fixed friendly reply for greetings, thanks and goodbyes."""
    text = question.strip().lower().rstrip(" .!?.,;:")
    if text in GREETINGS:
        return GREETING_REPLY
    if text in THANKS:
        return THANKS_REPLY
    if text in GOODBYES:
        return GOODBYE_REPLY
    return None


def _db_counts() -> tuple[int, int]:
    password = os.environ.get("DE_L2_POSTGRES_PW")
    if not password:
        raise RuntimeError("database password is not configured")
    with psycopg.connect(
        dbname=DB_NAME, password=password, **CONN_KW
    ) as conn, conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM chunks")
        chunks = cur.fetchone()[0]
        cur.execute("SELECT count(DISTINCT source) FROM chunks")
        documents = cur.fetchone()[0]
    return chunks, documents


@app.exception_handler(Exception)
async def unhandled_error(request, exc: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error. Please try again later."},
    )


@app.get("/health")
def health() -> dict:
    try:
        chunks, documents = _db_counts()
    except Exception:
        raise HTTPException(status_code=500, detail="Health check failed")
    return {"status": "ok", "chunks": chunks, "documents": documents}


class AskBody(BaseModel):
    question: str

    @field_validator("question")
    @classmethod
    def clean_question(cls, value: str) -> str:
        value = value.strip()
        if len(value) < 2 or len(value) > 500:
            raise ValueError(
                "question must be between 2 and 500 characters after trimming"
            )
        return value


@app.post("/ask")
def ask(body: AskBody) -> dict:
    reply = smalltalk_reply(body.question)
    if reply is not None:
        return {
            "answer": reply,
            "sources": [],
            "is_fallback": False,
            "trace": ["smalltalk"],
            "queries_used": [],
            "grade_verdicts": [],
            "verify_verdict": None,
            "unsupported_claims": [],
            "regeneration_count": 0,
            "llm_call_count": 0,
            "elapsed_seconds": 0.0,
        }
    try:
        result = run_agent(body.question)
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="The assistant could not answer right now. Please try again later.",
        )
    return {
        "answer": strip_sources(result.final_answer),
        "sources": result.sources,
        "is_fallback": bool(result.trace) and result.trace[-1] == "fallback",
        "trace": result.trace,
        "queries_used": result.queries_used,
        "grade_verdicts": result.grade_verdicts,
        "verify_verdict": result.verify_verdict,
        "unsupported_claims": result.unsupported_claims,
        "regeneration_count": result.regeneration_count,
        "llm_call_count": result.llm_call_count,
        "elapsed_seconds": result.elapsed_seconds,
    }
