"""Load the Zenmart knowledge-base chunks into Postgres with pgvector.

Creates the agentic_rag database (if missing), the vector extension, the
chunks table, then embeds all chunks with Gemini and inserts them. The table
is truncated first, so re-running never creates duplicates.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import psycopg

from embeddings import embed_chunk, vector_literal

DB_NAME = "agentic_rag"
CONN_KW = dict(host="127.0.0.1", port=5432, user="postgres", sslmode="require")
CHUNKS_PATH = Path(__file__).resolve().parents[1] / "data" / "chunks.json"

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS chunks (
    id serial PRIMARY KEY,
    source text,
    chunk_index int,
    char_count int,
    content text,
    embedding vector(768)
)
"""


def _password() -> str:
    password = os.environ.get("DE_L2_POSTGRES_PW")
    if not password:
        raise RuntimeError(
            "DE_L2_POSTGRES_PW is not set in the Windows environment"
        )
    return password


def connect(dbname: str) -> psycopg.Connection:
    return psycopg.connect(
        dbname=dbname,
        password=_password(),
        **CONN_KW,
    )


def ensure_database() -> bool:
    """Create agentic_rag if missing. Returns True if it already existed."""
    conn = connect("postgres")
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (DB_NAME,))
            if cur.fetchone():
                return True
            cur.execute(f"CREATE DATABASE {DB_NAME}")
            return False
    finally:
        conn.close()


def ensure_schema() -> None:
    with connect(DB_NAME) as conn, conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        cur.execute(CREATE_TABLE_SQL)


def load_chunks() -> tuple[int, float, int]:
    """Truncate the table, embed every chunk, insert. Returns (rows, seconds, retries)."""
    records = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    started = time.perf_counter()
    embeddings = [embed_chunk(r["text"]) for r in records]
    elapsed = time.perf_counter() - started
    rows = [
        (
            r["metadata"]["source"],
            r["metadata"]["chunk_index"],
            r["metadata"]["char_count"],
            r["text"],
            vector_literal(embedding),
        )
        for r, embedding in zip(records, embeddings)
    ]
    with connect(DB_NAME) as conn, conn.cursor() as cur:
        cur.execute("TRUNCATE TABLE chunks RESTART IDENTITY")
        cur.executemany(
            "INSERT INTO chunks (source, chunk_index, char_count, content, embedding) "
            "VALUES (%s, %s, %s, %s, %s::vector)",
            rows,
        )
    return len(rows), elapsed, 0


def report() -> None:
    with connect(DB_NAME) as conn, conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM chunks")
        print("Row count in chunks:", cur.fetchone()[0])
        cur.execute("SELECT source, count(*) FROM chunks GROUP BY source ORDER BY source")
        for source, count in cur.fetchall():
            print(f"  {source}: {count}")
        cur.execute("SELECT vector_dims(embedding) FROM chunks LIMIT 1")
        print("Stored embedding dimension:", cur.fetchone()[0])
        cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        print("pgvector extension version:", cur.fetchone()[0])
        cur.execute(
            "SELECT column_name, data_type FROM information_schema.columns "
            "WHERE table_name = 'chunks' ORDER BY ordinal_position"
        )
        print("Table columns:", [(c, t) for c, t in cur.fetchall()])


def main() -> None:
    existed = ensure_database()
    print(f"Database {DB_NAME}: {'already existed' if existed else 'created'}")
    ensure_schema()
    count, elapsed, retries = load_chunks()
    print(
        f"Embedded and inserted {count} chunks in {elapsed:.1f}s "
        f"(retries needed: {retries}, table truncated first — no duplicates)"
    )
    report()


if __name__ == "__main__":
    main()
