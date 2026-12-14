"""Offline tests: a stand-in embedder and reranker replace the downloaded models,
and the LLM call is mocked, so these run in seconds with no internet or Ollama.
Run:  pytest -q
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from rag import embeddings, retrieve  # noqa: E402


class _HashEmbedder:
    def encode(self, texts, **_):
        from sklearn.feature_extraction.text import HashingVectorizer
        hv = HashingVectorizer(n_features=384, alternate_sign=False, norm="l2")
        return hv.transform(texts).toarray().astype(np.float32)


class _OverlapReranker:
    def predict(self, pairs):
        return [len(set(q.lower().split()) & set(t.lower().split())) for q, t in pairs]


@pytest.fixture(scope="session")
def built_index(tmp_path_factory):
    embeddings._model = lambda: _HashEmbedder()
    retrieve._cross_encoder = lambda: _OverlapReranker()
    from rag import config, ingest
    config.INDEX_DIR = str(tmp_path_factory.mktemp("index"))
    ingest.main()
    return config.INDEX_DIR


def test_chunks_overlap():
    from rag.ingest import chunk_words
    words = [str(i) for i in range(100)]
    chunks = [c.split() for c in chunk_words(words, size=40, overlap=10)]
    assert chunks[0][-10:] == chunks[1][:10]
    assert chunks[-1][-1] == "99"


@pytest.mark.parametrize("mode", ["bm25", "vector", "hybrid", "rerank"])
def test_every_mode_returns_k_chunks(built_index, mode):
    r = retrieve.Retriever(built_index)
    got = r.search("What value of mu was used for FedProx?", k=4, mode=mode)
    assert len(got) == 4 and all("page" in c for c in got)


def test_bm25_finds_exact_fact(built_index):
    r = retrieve.Retriever(built_index)
    pages = [c["page"] for c in r.search("Dirichlet alpha 0.5 non-IID", k=4, mode="bm25")]
    assert 25 in pages


def test_api(built_index, monkeypatch):
    import app
    from rag.generate import NOT_FOUND, LLMError
    from fastapi.testclient import TestClient
    client = TestClient(app.app)

    monkeypatch.setattr(app, "generate", lambda q, c: "FedProx used mu = 0.1 [1].")
    r = client.post("/ask", json={"question": "What value of mu was used?"})
    assert r.status_code == 200 and r.json()["citations"][0]["ref"] == 1

    monkeypatch.setattr(app, "generate", lambda q, c: NOT_FOUND)
    r = client.post("/ask", json={"question": "What is the capital of Australia?"})
    assert r.json()["citations"] == []

    assert client.post("/ask", json={"question": "x"}).status_code == 422
    assert client.post("/ask", json={"question": "mu?", "mode": "magic"}).status_code == 422

    def down(q, c):
        raise LLMError("Could not reach the local LLM. Is Ollama running?")
    monkeypatch.setattr(app, "generate", down)
    assert client.post("/ask", json={"question": "What value of mu?"}).status_code == 503
