# Zenmart Support Knowledge Assistant

A customer-support assistant for the fictional e-commerce store **Zenmart** that answers policy questions only from a small set of company documents, shows the documents it used, and says when it does not know.

> **Portfolio project.** Zenmart is a fictional store and this is a demo built for a
> portfolio. It is not live production software and must not be used for real customers.

## Why it matters

Support bots that invent policy details are a risk: a customer can be told a refund takes 14 days when the policy says 7, and nobody notices until the complaint. This assistant is built so that it cannot answer from memory.

- Every answer is written from retrieved document chunks only.
- A separate verifier checks that every fact in the answer is actually written in those chunks, and the answer is regenerated (once) or refused if it is not.
- When the documents do not cover the question, the assistant says so instead of guessing.

The demo is deliberately transparent: the UI shows the step-by-step trace, the search queries, the chunk-level relevance decisions and the source document names for every answer.

## Architecture

The agent graph (LangGraph) — note the hard limits on both loops:

```mermaid
flowchart TD
    A[Question] --> B[retrieve: top 4 chunks from pgvector]
    B --> C[grade: LLM marks each chunk relevant yes or no]
    C -->|at least 1 chunk relevant| D[generate: answer from relevant chunks only]
    C -->|none relevant and rewrites left| E[rewrite: different search query]
    E --> B
    C -->|none relevant after 2 rewrites| F[fallback: could not find it]
    D --> G[verify: is every fact written in the chunks]
    G -->|supported| H[Answer returned with source names]
    G -->|not supported and 1 regeneration left| I[regenerate: rewrite without unsupported claims]
    I --> G
    G -->|not supported after 1 regeneration| F
```

The system around it:

```mermaid
flowchart LR
    U[User] --> UI[Streamlit UI<br/>port 8511]
    UI -->|HTTP /ask and /health| API[FastAPI<br/>port 8010]
    API --> AG[LangGraph agent]
    AG -->|grade, rewrite, generate, verify, regenerate| LLM[Groq LLM<br/>openai/gpt-oss-120b]
    AG -->|embed question and chunks| EMB[Gemini embeddings<br/>gemini-embedding-001, 768 dims]
    EMB --> AG
    AG -->|vector similarity search| DB[(PostgreSQL 17 + pgvector<br/>agentic_rag.chunks)]
```

## How it works

1. **Retrieve** - the question is embedded with Gemini and the top 4 chunks are fetched from the `chunks` table by cosine similarity.
2. **Grade** - one LLM call marks every retrieved chunk as relevant or not; only chunks that explicitly answer the question count.
3. **Rewrite if needed** - if nothing is relevant, the question is rewritten with different keywords and searched again, at most twice.
4. **Answer and verify** - the answer is written from the relevant chunks only, then a verifier checks each fact against those chunks; if a fact is not supported the answer is rewritten once, and if it still fails the agent falls back.
5. **Fall back honestly** - if the documents do not cover the question, the user is told the assistant could not find it and to contact support.

## Tech stack

| Layer | Choice |
|---|---|
| UI | Streamlit 1.67 (dark theme, chat UI, source badges, agent step expander) |
| API | FastAPI 0.162 + Uvicorn 0.54 (`/health`, `/ask`) |
| Orchestration | LangGraph 1.2 (`StateGraph`, 5 nodes plus regenerate and fallback) |
| LLM | Groq, model `openai/gpt-oss-120b` (grading, rewriting, answering, verifying) |
| Embeddings | Gemini `gemini-embedding-001`, 768 dimensions, via httpx |
| Vector store | PostgreSQL 17 with the pgvector extension (database `agentic_rag`, table `chunks`) |
| Data | 6 Markdown policy documents, chunked to 800 characters with 100 characters overlap |
| Tooling | uv, python-dotenv, psycopg 3 (binary), httpx |

## Evaluation

Full results: [`docs/eval_results.md`](docs/eval_results.md).

- 15 test questions sent through the real API: **15 / 15 passed**.
- 7 answerable questions answered correctly and checked against the document text
  (average **14.9 s**, maximum **47.2 s**).
- 5 out-of-scope questions (gift card, loyalty points, customs duties, capital of a country,
  shipping to Canada) returned the fallback sentence instead of guessing (average **22.6 s**,
  maximum **27.7 s**).
- 3 small-talk questions ("hi", "thanks", "bye") were answered without any LLM call.
- 2 of the answered questions needed the regeneration path and still passed.

## Screenshots

![Chat with a grounded answer](docs/screenshots/chat-answer.png)

![Chat with a not-found answer](docs/screenshots/chat-not-found.png)

![Agent step timeline](docs/screenshots/agent-steps.png)

## Quick start

**Prerequisites**

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/)
- PostgreSQL 17 with the pgvector extension available
- A Groq API key and a Gemini API key

**Configuration**

- `GROQ_API_KEY` and `GEMINI_API_KEY` go into a `.env` file in the project root
  (see `.env.example` for the names only).
- The Postgres password is read from the `DE_L2_POSTGRES_PW` environment variable.
- The UI reads `API_URL` if you want to point it at a different API address; it defaults
  to `http://127.0.0.1:8010`.

**Run it**

```bat
uv run python app\ingest.py
start.bat
```

- The API serves on **port 8010**.
- The Streamlit UI serves on **port 8511**.

Open <http://127.0.0.1:8511> in a browser.

## Project structure

```text
agentic-rag-support/
├── app/
│   ├── agent.py         # LangGraph agent: retrieve, grade, rewrite, generate, verify, regenerate, fallback
│   ├── api.py           # FastAPI backend: GET /health, POST /ask
│   ├── ui.py            # Streamlit chat UI
│   ├── chunking.py      # markdown chunker (800 characters, 100 characters overlap)
│   ├── embeddings.py    # Gemini embedding client (RETRIEVAL_DOCUMENT / RETRIEVAL_QUERY)
│   ├── ingest.py        # creates the database, table and loads all chunks
│   ├── retrieve.py      # vector similarity search over the chunks table
│   └── test_agent.py    # batch runner for the agent
├── data/
│   ├── docs/            # 6 Zenmart policy documents (markdown)
│   └── chunks.json      # chunked documents with metadata
├── docs/
│   ├── eval_results.md  # evaluation run and score summary
│   └── screenshots/     # UI screenshots
├── tests/
├── .streamlit/
│   └── config.toml      # dark theme
├── .env.example         # names of the environment variables only
├── start.bat            # starts the API and the UI in two windows
├── pyproject.toml
└── README.md
```

## Limitations

- The store, the policies and every price are fictional; this is a demo data set.
- English only.
- Answers take roughly 5 to 25 seconds on the free Groq tier.
- Retrieval is exact vector search with no index, which is fine for 18 chunks but will not
  scale as-is.
- The grader and the verifier are LLM calls, so they can still make mistakes. The hard
  limits (2 rewrites, 1 regeneration) keep those mistakes bounded, not impossible.
- There is no authentication, no rate limiting and no conversation memory beyond the
  browser session.

## Next ideas

- Add a second knowledge base for a second store and route questions between them.
- Cache embeddings and grade decisions so repeated questions cost nothing.
- Stream the verifier's verdict in the UI so long waits show progress.
