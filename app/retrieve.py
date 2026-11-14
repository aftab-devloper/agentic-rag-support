"""Semantic retrieval over the Zenmart pgvector store.

Embeds a question with Gemini (RETRIEVAL_QUERY) and returns the top chunks
by cosine similarity from the agentic_rag Postgres database.
"""

from __future__ import annotations

import os

import psycopg

from embeddings import embed_query, vector_literal

DB_NAME = "agentic_rag"
CONN_KW = dict(host="127.0.0.1", port=5432, user="postgres", sslmode="require")

SEARCH_SQL = """
SELECT source, chunk_index, content, 1 - (embedding <=> %s::vector) AS similarity
FROM chunks
ORDER BY embedding <=> %s::vector
LIMIT %s
"""


def search(question: str, top_k: int = 3) -> list[dict]:
    """Return the top_k most similar chunks to a question.

    Each result has source, chunk_index, content and a cosine similarity in [0, 1].
    """
    literal = vector_literal(embed_query(question))
    with psycopg.connect(
        dbname=DB_NAME,
        password=os.environ["DE_L2_POSTGRES_PW"],
        **CONN_KW,
    ) as conn, conn.cursor() as cur:
        cur.execute(SEARCH_SQL, (literal, literal, top_k))
        return [
            {
                "source": source,
                "chunk_index": index,
                "content": content,
                "similarity": float(similarity),
            }
            for source, index, content, similarity in cur.fetchall()
        ]


def main() -> None:
    questions = [
        ("Q1", "How many days do I have to return an item."),
        ("Q2", "What is the standard shipping fee."),
        ("Q3", "What happens after too many failed login attempts."),
        ("Q4", "How long is the warranty on Zenmart brand products."),
        ("Q5", "Can I pay with a gift card."),
    ]
    for label, question in questions:
        print(f"{label}: {question}")
        for rank, hit in enumerate(search(question), start=1):
            print(
                f"  {rank}. {hit['source']} chunk {hit['chunk_index']} "
                f"similarity={hit['similarity']:.4f}"
            )
        print()


if __name__ == "__main__":
    main()
