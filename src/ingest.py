"""Ingestion: load documents -> chunk -> embed -> persist in Chroma."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
from typing import List

from .config import settings


def load_file(path: Path) -> str:
    """Extract raw text from a supported file (.txt, .md, .pdf)."""
    from pypdf import PdfReader  # lazy: keep pure helpers import-light

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    raise ValueError(f"Unsupported file type: {suffix}")


def chunk_text(text: str, size: int, overlap: int) -> List[str]:
    """Simple sliding-window character chunker with overlap."""
    text = text.strip()
    if not text:
        return []
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def _chunk_id(source: str, index: int, content: str) -> str:
    digest = hashlib.sha1(f"{source}:{index}:{content}".encode()).hexdigest()[:16]
    return f"{Path(source).stem}-{index}-{digest}"


def ingest_directory(data_dir: str) -> int:
    """Ingest all supported files under data_dir. Returns chunk count."""
    from .llm import get_client
    from .retriever import get_collection

    client = get_client()
    collection = get_collection()

    root = Path(data_dir)
    files = [p for p in root.rglob("*") if p.suffix.lower() in {".txt", ".md", ".pdf"}]
    if not files:
        print(f"No supported files found under {data_dir}")
        return 0

    total = 0
    for path in files:
        text = load_file(path)
        chunks = chunk_text(text, settings.chunk_size, settings.chunk_overlap)
        if not chunks:
            continue
        source = str(path.relative_to(root))
        embeddings = client.embed(chunks)
        ids = [_chunk_id(source, i, c) for i, c in enumerate(chunks)]
        metadatas = [{"source": source, "chunk": i} for i in range(len(chunks))]
        collection.upsert(ids=ids, documents=chunks, embeddings=embeddings, metadatas=metadatas)
        total += len(chunks)
        print(f"Ingested {len(chunks):3d} chunks from {source}")

    print(f"\nDone. {total} chunks in collection '{settings.collection_name}'.")
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest documents into the vector store.")
    parser.add_argument("--data-dir", default=os.path.join("data", "sample_docs"))
    args = parser.parse_args()
    ingest_directory(args.data_dir)
