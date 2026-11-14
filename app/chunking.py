"""Chunking utilities for the Zenmart support knowledge base.

Splits markdown policy documents into chunks of about 800 characters with
about 100 characters of overlap, preferring paragraph and heading boundaries.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

CHUNK_SIZE = 800
OVERLAP = 100

DOCS_DIR = Path(__file__).resolve().parents[1] / "data" / "docs"
OUTPUT_PATH = Path(__file__).resolve().parents[1] / "data" / "chunks.json"


def split_blocks(text: str) -> list[str]:
    """Split markdown text into heading and paragraph blocks."""
    blocks: list[str] = []
    current: list[str] = []

    def flush_current() -> None:
        if current:
            joined = "\n".join(current).strip()
            if joined:
                blocks.append(joined)

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            flush_current()
            current = []
        elif stripped.startswith("#"):
            flush_current()
            current = [stripped]
        else:
            current.append(stripped)
    flush_current()
    return blocks


def split_long_block(block: str, max_len: int) -> list[str]:
    """Split a block longer than max_len into word-boundary windows."""
    pieces: list[str] = []
    pos = 0
    n = len(block)
    while pos < n:
        end = min(pos + max_len, n)
        if end < n:
            cut = block.rfind(" ", pos, end)
            if cut > pos:
                end = cut
        piece = block[pos:end].strip()
        if piece:
            pieces.append(piece)
        if end >= n:
            break
        pos = end
        while pos < n and block[pos].isspace():
            pos += 1
    return pieces or [block]


def tail_overlap(text: str, overlap: int) -> str:
    """Return the last `overlap` characters of text, snapped to a word boundary."""
    if not text:
        return ""
    window = text[-overlap:]
    match = re.search(r"\S", window)
    if not match:
        return ""
    return window[match.start():].rstrip()


def chunk_text(
    text: str, chunk_size: int = CHUNK_SIZE, overlap: int = OVERLAP
) -> list[str]:
    """Split text into chunks of about `chunk_size` characters with `overlap`.

    Chunks prefer paragraph and heading boundaries. Each new chunk begins
    with the last `overlap` characters of the previous chunk.
    """
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap")

    unit_limit = chunk_size - overlap
    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0

    def flush() -> None:
        nonlocal buf, buf_len
        if buf:
            joined = "\n\n".join(buf).strip()
            if joined:
                chunks.append(joined)
        buf = []
        buf_len = 0

    for block in split_blocks(text):
        units = [block] if len(block) <= unit_limit else split_long_block(block, unit_limit)
        for unit in units:
            if buf and buf_len + 2 + len(unit) > chunk_size:
                flush()
                tail = tail_overlap(chunks[-1], overlap)
                if tail:
                    buf = [tail]
                    buf_len = len(tail)
            buf.append(unit)
            buf_len += len(unit) + (2 if len(buf) > 1 else 0)
    flush()
    return chunks


def chunk_document(
    text: str, source: str, chunk_size: int = CHUNK_SIZE, overlap: int = OVERLAP
) -> list[dict]:
    """Chunk one document and attach metadata to every chunk."""
    return [
        {
            "text": chunk,
            "metadata": {
                "source": source,
                "chunk_index": index,
                "char_count": len(chunk),
            },
        }
        for index, chunk in enumerate(chunk_text(text, chunk_size, overlap))
    ]


def build_chunks(
    docs_dir: Path = DOCS_DIR, output_path: Path = OUTPUT_PATH
) -> list[dict]:
    """Chunk every markdown document in docs_dir and write chunks.json."""
    records: list[dict] = []
    for path in sorted(docs_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        records.extend(chunk_document(text, source=path.name))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return records


def main() -> None:
    records = build_chunks()
    counts = Counter(r["metadata"]["source"] for r in records)
    sizes = [r["metadata"]["char_count"] for r in records]
    print(f"Documents chunked: {len(counts)}")
    for source in sorted(counts):
        print(f"  {source}: {counts[source]} chunks")
    print(f"Total chunks: {len(records)}")
    print(
        f"Chunk length (chars): min={min(sizes)} "
        f"avg={sum(sizes) / len(sizes):.1f} max={max(sizes)}"
    )
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
