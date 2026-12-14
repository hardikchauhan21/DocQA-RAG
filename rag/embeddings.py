"""Text to vectors. The same model must embed the documents and the questions."""
from functools import lru_cache

import numpy as np

from rag import config


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.EMBED_MODEL)


def embed(texts):
    """Return L2-normalised float32 vectors, so a dot product equals cosine similarity."""
    vecs = _model().encode(list(texts), batch_size=32, normalize_embeddings=True,
                           show_progress_bar=False)
    return np.asarray(vecs, dtype=np.float32)
