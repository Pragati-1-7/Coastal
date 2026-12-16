"""Hybrid retrieval: dense (Qwen3-Embedding via Ollama, stored in ChromaDB) + BM25 keyword,
fused with Reciprocal Rank Fusion. BM25 helps with exact words like 'PET', 'RUCO', 'बोतल';
dense search handles cross-lingual questions (Hindi question -> English document)."""
from __future__ import annotations

import math
import re
from collections import Counter

import chromadb
import ollama

from .config import CHROMA_DIR, COLLECTION, EMBED_MODEL, EMBED_TIMEOUT, OLLAMA_HOST, TOP_K

_TOK = re.compile(r"[a-z0-9ऀ-ॿ]+")
QUERY_INSTRUCT = "Instruct: Given a question from a waste seller in Mumbai, retrieve passages that answer it\nQuery: "


def tokenize(text: str) -> list[str]:
    return _TOK.findall(text.lower())


def embed(texts: list[str], timeout: float | None = None) -> list[list[float]]:
    client = ollama.Client(host=OLLAMA_HOST, timeout=timeout or EMBED_TIMEOUT)
    return client.embed(model=EMBED_MODEL, input=texts)["embeddings"]


class BM25:
    def __init__(self, docs: list[str], k1=1.5, b=0.75):
        self.toks = [tokenize(d) for d in docs]
        self.k1, self.b = k1, b
        self.avg = sum(map(len, self.toks)) / max(1, len(self.toks))
        df = Counter(t for d in self.toks for t in set(d))
        n = len(self.toks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in self.toks]

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, d in zip(self.tf, self.toks):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avg))
            out.append(s)
        return out


class Retriever:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.col = self.client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
        data = self.col.get(include=["documents", "metadatas"])
        self.ids, self.docs, self.metas = data["ids"], data["documents"], data["metadatas"]
        self.bm25 = BM25(self.docs) if self.docs else None

    @property
    def ready(self) -> bool:
        return bool(self.docs)

    def search(self, query: str, k: int = TOP_K) -> list[dict]:
        if not self.ready:
            return []
        rankings: list[list[str]] = []
        dense_sim = {}
        try:
            qv = embed([QUERY_INSTRUCT + query])[0]
            res = self.col.query(query_embeddings=[qv], n_results=min(k * 3, len(self.ids)))
            rankings.append(res["ids"][0])
            dense_sim = {i: 1 - d for i, d in zip(res["ids"][0], res["distances"][0])}
        except Exception:
            pass  # embedding model down -> keyword-only still works
        bm = self.bm25.scores(query)
        order = sorted(range(len(bm)), key=lambda i: -bm[i])[: k * 3]
        rankings.append([self.ids[i] for i in order if bm[i] > 0])

        fused: dict[str, float] = {}
        for ranking in rankings:
            for r, cid in enumerate(ranking):
                fused[cid] = fused.get(cid, 0) + 1 / (60 + r)
        top = sorted(fused, key=lambda c: -fused[c])[:k]
        idx = {cid: i for i, cid in enumerate(self.ids)}
        return [{"id": c, "text": self.docs[idx[c]], "source": self.metas[idx[c]].get("source"),
                 "title": self.metas[idx[c]].get("title"), "score": round(fused[c], 4),
                 "dense": round(dense_sim.get(c, 0), 3)} for c in top]
