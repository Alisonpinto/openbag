"""Tests for embeddings, ChromaDB vector store, and RAG retrieval pipeline."""

from __future__ import annotations

import hashlib
from pathlib import Path

from openbag.rag import RAGPipeline, RepositoryRetriever
from openbag.repository import CodeChunk
from openbag.vectorstore import ChromaVectorStore, sanitize_collection_name


class FakeEmbedder:
    """Deterministic offline embedder using simple keyword hashing for unit tests."""

    _KEYWORDS = ("auth", "token", "login", "database", "sql", "cli", "typer", "config")

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        lowered = query.lower()
        vec = [float(lowered.count(kw)) for kw in self._KEYWORDS]
        digest = hashlib.sha256(lowered.encode("utf-8")).digest()
        vec.append((digest[0] / 255.0) * 0.01)
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]


def test_sanitize_collection_name() -> None:
    """Collection names are sanitized to valid ChromaDB identifiers."""
    assert sanitize_collection_name("octocat/Hello-World") == "openbag_octocat_Hello-World"
    assert sanitize_collection_name("///") == "openbag_default"


def test_chroma_vector_store_upsert_and_query(tmp_path: Path) -> None:
    """ChromaVectorStore persists chunks and returns ranked similarity matches."""
    embedder = FakeEmbedder()
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma")

    chunks = [
        CodeChunk(
            chunk_id="auth.py:1-10:0",
            file_path="auth.py",
            language="python",
            content="def verify_token(token): return check_auth(token)",
            start_line=1,
            end_line=10,
            symbol_name="verify_token",
            symbol_kind="function",
        ),
        CodeChunk(
            chunk_id="db.py:1-10:0",
            file_path="db.py",
            language="python",
            content="def connect_database(): return sql_engine()",
            start_line=1,
            end_line=10,
            symbol_name="connect_database",
            symbol_kind="function",
        ),
    ]

    count = store.upsert_chunks(
        "owner/repo", chunks, embedder.embed_texts([c.content for c in chunks])
    )
    assert count == 2
    assert store.count("owner/repo") == 2

    matches = store.query(
        "owner/repo", embedder.embed_query("How is auth token verified?"), top_k=1
    )
    assert len(matches) == 1
    assert matches[0].file_path == "auth.py"
    assert matches[0].symbol_name == "verify_token"


def test_rag_pipeline_index_and_format_context() -> None:
    """RAGPipeline indexes chunks, retrieves matches, and formats prompt context."""
    embedder = FakeEmbedder()
    store = ChromaVectorStore(ephemeral=True)
    retriever = RepositoryRetriever(embedder=embedder, vector_store=store)
    pipeline = RAGPipeline(retriever=retriever)

    chunks = [
        CodeChunk(
            chunk_id="cli.py:1-5:0",
            file_path="cli.py",
            language="python",
            content="app = typer.Typer()\n# cli entrypoint",
            start_line=1,
            end_line=5,
        )
    ]

    result = pipeline.index_repository("demo/repo", chunks)
    assert result.chunks_indexed == 1
    assert result.collection_name == "openbag_demo_repo"

    matches = pipeline.retrieve_context("demo/repo", "Where is the typer cli?", top_k=1)
    assert len(matches) == 1
    formatted = pipeline.format_context(matches)
    assert "File: cli.py" in formatted
    assert "Lines: 1-5" in formatted
    assert "typer.Typer()" in formatted
