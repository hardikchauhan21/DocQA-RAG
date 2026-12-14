"""Step 1: read documents, split them into overlapping chunks, embed them, save a FAISS index.

Run:  python -m rag.ingest
"""
import json
import os
import re

import faiss
import numpy as np
from pypdf import PdfReader

from rag import config
from rag.embeddings import embed


def read_pages(path):
    """Yield (page_number, text) for a PDF or a .txt file (a .txt counts as page 1)."""
    if path.lower().endswith(".pdf"):
        for i, page in enumerate(PdfReader(path).pages, start=1):
            yield i, page.extract_text() or ""
    elif path.lower().endswith(".txt"):
        with open(path, encoding="utf-8") as f:
            yield 1, f.read()


def clean(text):
    text = text.replace("“", '"').replace("”", '"').replace("’", "'")
    return re.sub(r"\s+", " ", text).strip()


def chunk_words(words, size, overlap):
    """Sliding window over words. Overlap keeps a sentence that crosses a boundary retrievable."""
    step = size - overlap
    for start in range(0, max(len(words) - overlap, 1), step):
        yield " ".join(words[start:start + size])


def build_chunks(data_dir=None):
    data_dir = data_dir or config.DATA_DIR
    chunks = []
    for name in sorted(os.listdir(data_dir)):
        path = os.path.join(data_dir, name)
        for page, text in read_pages(path):
            words = clean(text).split()
            if len(words) < 15:          # skip near-empty pages (title pages, figures)
                continue
            for piece in chunk_words(words, config.CHUNK_WORDS, config.CHUNK_OVERLAP):
                chunks.append({"id": len(chunks), "source": name, "page": page, "text": piece})
    return chunks


def main():
    chunks = build_chunks()
    if not chunks:
        raise SystemExit(f"No text found in {config.DATA_DIR}/. Add PDF or .txt files first.")
    print(f"Built {len(chunks)} chunks from {config.DATA_DIR}/")

    vectors = embed([c["text"] for c in chunks])          # normalised, shape (n, d)
    index = faiss.IndexFlatIP(vectors.shape[1])           # inner product = cosine on unit vectors
    index.add(vectors.astype(np.float32))

    os.makedirs(config.INDEX_DIR, exist_ok=True)
    faiss.write_index(index, os.path.join(config.INDEX_DIR, "faiss.index"))
    with open(os.path.join(config.INDEX_DIR, "chunks.jsonl"), "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")
    print(f"Saved index ({index.ntotal} vectors, dim {vectors.shape[1]}) to {config.INDEX_DIR}/")


if __name__ == "__main__":
    main()
