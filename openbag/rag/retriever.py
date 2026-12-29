"""Semantic retrieval over indexed repository chunks."""

from __future__ import annotations

from openbag.config import get_settings
from openbag.embeddings.generator import EmbeddingProvider, get_embedding_generator
from openbag.repository.chunker import CodeChunk
from openbag.vectorstore.chroma import ChromaVectorStore, StoredMatch


class RepositoryRetriever:
    """Indexes code chunks and retrieves relevant context for natural-language queries."""

    def __init__(
        self,
        embedder: EmbeddingProvider | None = None,
        vector_store: ChromaVectorStore | None = None,
    ) -> None:
        self.embedder = embedder or get_embedding_generator()
        self.vector_store = vector_store or ChromaVectorStore()

    def index_chunks(
        self,
        repo_name: str,
        chunks: list[CodeChunk],
        reset: bool = True,
    ) -> int:
        """Embed and store repository chunks in the vector store."""
        if reset:
            self.vector_store.reset_collection(repo_name)
        if not chunks:
            return 0
        texts = [chunk.content for chunk in chunks]
        embeddings = self.embedder.embed_texts(texts)
        return self.vector_store.upsert_chunks(repo_name, chunks, embeddings)

    def retrieve(
        self,
        repo_name: str,
        query: str,
        top_k: int | None = None,
    ) -> list[StoredMatch]:
        """Retrieve the most relevant chunks for a query."""
        limit = top_k or get_settings().retrieval_top_k
        query_vec = self.embedder.embed_query(query)
        return self.vector_store.query(repo_name, query_vec, top_k=limit)
