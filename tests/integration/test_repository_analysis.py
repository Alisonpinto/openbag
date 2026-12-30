"""Integration tests for end-to-end repository loading, parsing, chunking, and indexing."""

from __future__ import annotations

from pathlib import Path

import pytest

from openbag.cli.setup import _is_embedding_cached
from openbag.config import get_settings
from openbag.embeddings import SentenceTransformerEmbedder
from openbag.github import load_local_git_repository
from openbag.rag import RAGPipeline, RepositoryRetriever
from openbag.repository import chunk_repository, load_local_repository_files
from openbag.vectorstore import ChromaVectorStore

from .conftest import DeterministicEmbedder

pytestmark = pytest.mark.integration


def test_full_local_repository_processing_and_reindexing(
    py_git_repo: Path,
    isolated_openbag_env: Path,
) -> None:
    """Loads, filters, parses, chunks, indexes, retrieves, and re-indexes without duplicates."""
    meta = load_local_git_repository(py_git_repo)
    loaded = load_local_repository_files(py_git_repo)

    loaded_paths = {f.path for f in loaded}
    assert "src/auth.py" in loaded_paths
    assert "assets/logo.png" not in loaded_paths
    assert ".venv/ignored.py" not in loaded_paths

    chunks = chunk_repository(loaded)
    assert len(chunks) > 0, "Repository indexing produced no chunks."

    store = ChromaVectorStore(persist_dir=isolated_openbag_env / "chroma")
    pipeline = RAGPipeline(
        retriever=RepositoryRetriever(embedder=DeterministicEmbedder(), vector_store=store)
    )
    res1 = pipeline.index_repository(meta.full_name, chunks, reset=True)
    assert res1.chunks_indexed == len(chunks)

    # Re-indexing must not create duplicate records
    res2 = pipeline.index_repository(meta.full_name, chunks, reset=True)
    assert store.count(meta.full_name) == res1.chunks_indexed == res2.chunks_indexed

    matches = pipeline.retrieve_context(meta.full_name, "How does verify_token work?", top_k=3)
    assert matches, "Retrieval returned no relevant context."
    assert any(m.file_path == "src/auth.py" and m.symbol_name == "verify_token" for m in matches)


def test_empty_repository_produces_zero_chunks(
    empty_git_repo: Path,
    isolated_openbag_env: Path,
) -> None:
    """Empty repositories are handled cleanly without crashing."""
    meta = load_local_git_repository(empty_git_repo)
    loaded = load_local_repository_files(empty_git_repo)
    chunks = chunk_repository(loaded)

    assert loaded == []
    assert chunks == []

    store = ChromaVectorStore(persist_dir=isolated_openbag_env / "chroma")
    pipeline = RAGPipeline(
        retriever=RepositoryRetriever(embedder=DeterministicEmbedder(), vector_store=store)
    )
    res = pipeline.index_repository(meta.full_name, chunks)
    assert res.chunks_indexed == 0
    assert pipeline.retrieve_context(meta.full_name, "anything") == []


def test_optional_local_sentence_transformer_embedding(
    py_git_repo: Path,
    tmp_path: Path,
) -> None:
    """Exercises real SentenceTransformerEmbedder only when model is already cached locally."""
    model_name = get_settings().embedding_model
    if not _is_embedding_cached(model_name):
        pytest.skip(f"Embedding model '{model_name}' not cached locally.")

    loaded = load_local_repository_files(py_git_repo)
    chunks = chunk_repository(loaded)[:4]
    store = ChromaVectorStore(persist_dir=tmp_path / "real_emb_chroma")
    pipeline = RAGPipeline(
        retriever=RepositoryRetriever(
            embedder=SentenceTransformerEmbedder(model_name=model_name),
            vector_store=store,
        )
    )
    res = pipeline.index_repository("local/real-emb", chunks)
    assert res.chunks_indexed == len(chunks)
    matches = pipeline.retrieve_context("local/real-emb", "token verification", top_k=2)
    assert len(matches) >= 1
