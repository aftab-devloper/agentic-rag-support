"""Gemini embedding client for the Zenmart support knowledge base.

Calls the Gemini REST API through httpx. The API key is read from the
GEMINI_API_KEY variable in the project root .env file and is never logged.
"""

from __future__ import annotations

import os
import time

import httpx
from dotenv import load_dotenv

MODEL = "gemini-embedding-001"
DIMENSION = 768
MAX_RETRIES = 3
RETRY_WAIT_SECONDS = 5
API_URL = (
    f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:embedContent"
)


class EmbeddingError(RuntimeError):
    """Raised when embedding fails after all retries."""


def _api_key() -> str:
    load_dotenv()
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise EmbeddingError("GEMINI_API_KEY is not set in the project .env file")
    return key


def vector_literal(values: list[float]) -> str:
    """Format a float list as a pgvector string literal, e.g. '[0.1,0.2]'."""
    return "[" + ",".join(str(v) for v in values) + "]"


def _embed(text: str, task_type: str) -> list[float]:
    payload = {
        "model": f"models/{MODEL}",
        "content": {"parts": [{"text": text}]},
        "taskType": task_type,
        "outputDimensionality": DIMENSION,
    }
    headers = {"x-goog-api-key": _api_key()}
    last_error = ""
    for attempt in range(MAX_RETRIES + 1):  # 1 initial call + up to 3 retries
        try:
            response = httpx.post(API_URL, json=payload, headers=headers, timeout=30.0)
        except httpx.HTTPError as exc:
            last_error = f"network error: {type(exc).__name__}"
        else:
            if response.status_code == 404:
                raise EmbeddingError(
                    f"model {MODEL} not found (HTTP 404): "
                    f"{response.json().get('error', {}).get('message', '')} — stopping, not trying other model names"
                )
            if response.status_code == 200:
                values = response.json().get("embedding", {}).get("values")
                if not values:
                    raise EmbeddingError("response contained no embedding values")
                return values
            last_error = f"HTTP {response.status_code}"
            try:
                error = response.json().get("error", {})
                last_error += f" {error.get('status', '')}: {error.get('message', '')}"
            except Exception:
                pass
        if attempt < MAX_RETRIES:
            time.sleep(RETRY_WAIT_SECONDS)
    raise EmbeddingError(
        f"embedding failed after {MAX_RETRIES} retries. Last error: {last_error}"
    )


def embed_chunk(text: str) -> list[float]:
    """Embed a knowledge-base chunk with task type RETRIEVAL_DOCUMENT."""
    return _embed(text, "RETRIEVAL_DOCUMENT")


def embed_query(text: str) -> list[float]:
    """Embed a user question with task type RETRIEVAL_QUERY."""
    return _embed(text, "RETRIEVAL_QUERY")


if __name__ == "__main__":
    vector = embed_chunk("Zenmart standard shipping costs $4.99.")
    print(f"smoke test OK: {len(vector)}-dimensional vector returned")
