"""Embedding backends.

Default: TF-IDF vectors (no model download, runs anywhere).
Optional: sentence-transformers for true semantic embeddings (set EMBEDDER=sbert).
"""
import os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class TfidfEmbedder:
    name = "tfidf"

    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.fitted = False

    def fit(self, corpus: list[str]):
        self.vectorizer.fit(corpus)
        self.fitted = True

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.vectorizer.transform(texts).toarray()


class SbertEmbedder:
    name = "sentence-transformers"

    def __init__(self, model="all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # pip install sentence-transformers
        self.model = SentenceTransformer(model)

    def fit(self, corpus):          # pretrained: nothing to fit
        pass

    def encode(self, texts):
        return self.model.encode(texts, normalize_embeddings=True)


def get_embedder():
    """Semantic embeddings (sentence-transformers) by default; TF-IDF fallback if unavailable.
    Set EMBEDDER=tfidf to force the lightweight backend (used by the tests)."""
    if os.getenv("EMBEDDER") == "tfidf":
        return TfidfEmbedder()
    try:
        return SbertEmbedder()
    except Exception:
        return TfidfEmbedder()
