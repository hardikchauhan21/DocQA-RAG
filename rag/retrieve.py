"""Step 2: find the chunks most relevant to a question.

Three retrievers, so they can be compared in eval.py:
  vector : cosine similarity of embeddings (FAISS) - good at meaning and paraphrase
  bm25   : keyword scoring - good at exact terms, numbers and names
  hybrid : both, merged with reciprocal rank fusion (RRF)
  rerank : hybrid's top candidates re-scored by a cross-encoder, which reads the question
           and each chunk together (slower, but more precise than comparing two vectors)
"""
from functools import lru_cache
import json
import os
import re

import faiss
from rank_bm25 import BM25Okapi

from rag import config
from rag.embeddings import embed

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def tokenize(text):
    return _TOKEN.findall(text.lower())


@lru_cache(maxsize=1)
def _cross_encoder():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(config.RERANK_MODEL)


class Retriever:
    def __init__(self, index_dir=None):
        index_dir = index_dir or config.INDEX_DIR
        path = os.path.join(index_dir, "faiss.index")
        if not os.path.exists(path):
            raise FileNotFoundError("No index found. Run: python -m rag.ingest")
        self.index = faiss.read_index(path)
        with open(os.path.join(index_dir, "chunks.jsonl"), encoding="utf-8") as f:
            self.chunks = [json.loads(line) for line in f]
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])

    def vector_ranked(self, question, n):
        scores, ids = self.index.search(embed([question]), n)
        return [int(i) for i in ids[0] if i != -1]

    def bm25_ranked(self, question, n):
        scores = self.bm25.get_scores(tokenize(question))
        return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n]

    def hybrid_ranked(self, question, n):
        """Reciprocal rank fusion: score = sum of 1 / (RRF_K + rank) over both lists."""
        fused = {}
        for ranking in (self.vector_ranked(question, n), self.bm25_ranked(question, n)):
            for rank, cid in enumerate(ranking, start=1):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (config.RRF_K + rank)
        return sorted(fused, key=fused.get, reverse=True)[:n]

    def search(self, question, k=config.TOP_K, mode=None):
        mode = mode or ("rerank" if config.RERANK else "hybrid")
        n = config.CANDIDATES
        if mode == "vector":
            ranked = self.vector_ranked(question, k)
        elif mode == "bm25":
            ranked = self.bm25_ranked(question, k)
        elif mode == "hybrid":
            ranked = self.hybrid_ranked(question, k)
        elif mode == "rerank":
            candidates = self.hybrid_ranked(question, n)
            scores = _cross_encoder().predict([(question, self.chunks[i]["text"]) for i in candidates])
            ranked = [c for _, c in sorted(zip(scores, candidates), key=lambda t: t[0], reverse=True)][:k]
        else:
            raise ValueError(f"Unknown retrieval mode: {mode}")
        return [self.chunks[i] for i in ranked]
