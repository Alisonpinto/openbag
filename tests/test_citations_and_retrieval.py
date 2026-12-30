"""Tests for retrieval ranking, deduplication, citation validation, and insufficient context."""

from __future__ import annotations

from openbag.llm import CODEBASE_QA_SYSTEM_PROMPT
from openbag.rag import (
    ConversationManager,
    RAGPipeline,
    RepositoryRetriever,
    build_verified_citations,
    extract_citations_from_text,
    validate_answer_citations,
)
from openbag.repository import CodeChunk
from openbag.vectorstore import ChromaVectorStore, StoredMatch


class _ConstantEmbedder:
    """Embedder returning identical vectors to test metadata reranking and deduplication."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        return [0.5, 0.5, 0.5]


class _OrthogonalEmbedder:
    """Embedder producing far-apart vectors for unrelated queries."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        return [-1.0, 0.0, 0.0]


def test_retriever_prioritizes_exact_symbol_and_filename_and_deduplicates() -> None:
    """Retriever boosts exact symbol/filename matches and removes overlapping chunks."""
    retriever = RepositoryRetriever(
        embedder=_ConstantEmbedder(),
        vector_store=ChromaVectorStore(ephemeral=True),
    )
    chunks = [
        CodeChunk(
            chunk_id="misc.py:1-20:0",
            file_path="misc.py",
            language="python",
            content="def helper(): return 1",
            start_line=1,
            end_line=20,
            symbol_name="helper",
            symbol_kind="function",
        ),
        CodeChunk(
            chunk_id="src/auth.py:10-30:0",
            file_path="src/auth.py",
            language="python",
            content="def verify_token(token): return True",
            start_line=10,
            end_line=30,
            symbol_name="verify_token",
            symbol_kind="function",
        ),
        # Overlapping chunk in the same file
        CodeChunk(
            chunk_id="src/auth.py:12-28:1",
            file_path="src/auth.py",
            language="python",
            content="def verify_token(token): return True",
            start_line=12,
            end_line=28,
            symbol_name="verify_token",
            symbol_kind="function",
        ),
    ]
    retriever.index_chunks("demo/repo", chunks)

    matches = retriever.retrieve("demo/repo", "Explain verify_token in src/auth.py", top_k=2)
    assert len(matches) == 2
    assert matches[0].file_path == "src/auth.py"
    assert matches[0].symbol_name == "verify_token"
    assert matches[0].start_line == 10
    assert matches[0].end_line == 30
    assert matches[1].file_path == "misc.py"


def test_citation_extraction_deduplication_and_validation() -> None:
    """Extracts citations, removes duplicates, and flags unsupported references."""
    matches = [
        StoredMatch(
            chunk_id="src/auth.py:42-68:0",
            content="def verify_token(): pass",
            file_path="src/auth.py",
            language="python",
            start_line=42,
            end_line=68,
            symbol_name="verify_token",
            symbol_kind="function",
        )
    ]
    verified_refs = build_verified_citations([matches[0], matches[0]])
    assert len(verified_refs) == 1
    assert verified_refs[0].format_location() == "src/auth.py:42-68"

    answer = (
        "See `src/auth.py:45-60` (and again `src/auth.py:45-60`), "
        "not `src/fake.py:10-20` or `src/auth.py:200-220`, and check https://example.com:8080/a."
    )
    extracted = extract_citations_from_text(answer)
    assert [c.format_location() for c in extracted] == [
        "src/auth.py:45-60",
        "src/fake.py:10-20",
        "src/auth.py:200-220",
    ]

    sanitized, verified, unsupported = validate_answer_citations(answer, matches)
    assert [c.format_location() for c in verified] == ["src/auth.py:45-60"]
    assert [c.format_location() for c in unsupported] == [
        "src/fake.py:10-20",
        "src/auth.py:200-220",
    ]
    assert "src/fake.py:10-20 [unverified]" in sanitized
    assert "src/auth.py:200-220 [unverified]" in sanitized
    assert "src/auth.py:45-60 [unverified]" not in sanitized


def test_hallucination_resistant_prompt_and_insufficient_context() -> None:
    """System prompt forbids fabrication; insufficient context skips LLM in sync and stream."""
    assert "primary source of truth" in CODEBASE_QA_SYSTEM_PROMPT
    assert "Do NOT invent" in CODEBASE_QA_SYSTEM_PROMPT

    class _CountingLLM:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, prompt: str, system_prompt: str | None = None, history=None) -> str:
            self.calls += 1
            return "Should not be called"

        def stream_generate(self, prompt: str, system_prompt: str | None = None, history=None):
            self.calls += 1
            yield "Should not be called"

    pipeline = RAGPipeline(
        retriever=RepositoryRetriever(
            embedder=_OrthogonalEmbedder(),
            vector_store=ChromaVectorStore(ephemeral=True),
        )
    )
    llm = _CountingLLM()

    # Empty index
    empty_res = pipeline.answer_question("empty/repo", "Which database?", llm=llm)
    assert "not been indexed yet" in empty_res.answer
    assert llm.calls == 0

    # Indexed repo, but no relevant match passes threshold
    pipeline.index_repository(
        "demo/repo",
        [
            CodeChunk(
                chunk_id="cli.py:1-5:0",
                file_path="cli.py",
                language="python",
                content="print('hello')",
                start_line=1,
                end_line=5,
            )
        ],
    )
    conv = ConversationManager()
    no_match_res = pipeline.answer_question(
        "demo/repo",
        "Which database does this application use?",
        llm=llm,
        conversation=conv,
    )
    assert "couldn't find enough information" in no_match_res.answer
    assert llm.calls == 0
    assert len(conv) == 0

    matches, stream = pipeline.stream_answer_question(
        "demo/repo",
        "Which database does this application use?",
        llm=llm,
        conversation=conv,
    )
    assert matches == []
    assert "couldn't find enough information" in "".join(stream)
    assert llm.calls == 0
