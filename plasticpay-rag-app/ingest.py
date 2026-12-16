"""Build the vector store: knowledge/*.md + price list generated from data/prices.json.

    python ingest.py          # (re)build
"""
from __future__ import annotations

import hashlib
import re
import sys

import chromadb

from app.config import CHROMA_DIR, CHUNK_CHARS, COLLECTION, KNOWLEDGE_DIR
from app.prices import price_table_markdown
from app.retriever import embed


def split_markdown(text: str, source: str) -> list[dict]:
    """Split on '## ' sections; long sections are split on paragraphs. Doc title is
    prefixed to every chunk so each chunk stands on its own."""
    title = (re.search(r"^# (.+)$", text, re.M) or [None, source])[1]
    sections = re.split(r"(?m)^## ", text)
    chunks = []
    for sec in sections[1:] if len(sections) > 1 else sections:
        heading, _, body = sec.partition("\n")
        paras, buf, local = [p.strip() for p in body.split("\n\n") if p.strip()], "", []
        for p in paras:
            if buf and len(buf) + len(p) > CHUNK_CHARS:
                local.append(buf)
                buf = ""
            buf = f"{buf}\n\n{p}" if buf else p
        if buf:
            local.append(buf)
        chunks += [f"[{title} > {heading.strip()}]\n{c}" for c in local]
    return [{"text": c, "source": source, "title": title} for c in chunks]


def main():
    docs = []
    for f in sorted(KNOWLEDGE_DIR.glob("*.md")):
        docs += split_markdown(f.read_text(encoding="utf-8"), f.name)
    docs += split_markdown(price_table_markdown(), "prices.json")
    print(f"{len(docs)} chunks from {len(list(KNOWLEDGE_DIR.glob('*.md')))} docs + price list")

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    B = 16
    for i in range(0, len(docs), B):
        batch = docs[i:i + B]
        vecs = embed([d["text"] for d in batch], timeout=300)
        col.add(ids=[hashlib.md5(d["text"].encode()).hexdigest()[:16] + f"-{i + j}" for j, d in enumerate(batch)],
                documents=[d["text"] for d in batch], embeddings=vecs,
                metadatas=[{"source": d["source"], "title": d["title"]} for d in batch])
        print(f"  embedded {min(i + B, len(docs))}/{len(docs)}", flush=True)
    print("done:", CHROMA_DIR)


if __name__ == "__main__":
    sys.exit(main())
