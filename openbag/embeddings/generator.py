"""Embedding generation using Sentence Transformers."""

from __future__ import annotations

from typing import Protocol

from openbag.config import get_settings


class EmbeddingProvider(Protocol):
    """Protocol for text embedding generators."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate embedding vectors for a batch of texts."""

    def embed_query(self, query: str) -> list[float]:
        """Generate an embedding vector for a single query string."""


class SentenceTransformerEmbedder:
    """Lazy-loading SentenceTransformer embedding generator."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or get_settings().embedding_model
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Encode a list of texts into float vectors."""
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(texts, normalize_embeddings=True)
        return [vec.tolist() for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        """Encode a single query string into a float vector."""
        return self.embed_texts([query])[0]


def get_embedding_generator(model_name: str | None = None) -> SentenceTransformerEmbedder:
    """Create the default SentenceTransformer embedding generator."""
    return SentenceTransformerEmbedder(model_name=model_name)
