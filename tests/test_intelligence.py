"""Tests for Phase 6 RepositoryAnalyzer intelligence features."""

from __future__ import annotations

from openbag.config import DifficultyLevel
from openbag.github import GitHubIssue, IssueComment
from openbag.intelligence import IssueClassifier, RepositoryAnalyzer
from openbag.llm import LLMError
from openbag.rag import RAGPipeline, RepositoryRetriever
from openbag.repository import CodeChunk, LoadedFile, chunk_repository
from openbag.vectorstore import ChromaVectorStore, StoredMatch


class _FakeEmbedder:
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        lowered = query.lower()
        return [
            float("auth" in lowered or "token" in lowered or "verify_token" in lowered),
            float("settings" in lowered or "config" in lowered or "architecture" in lowered),
            0.1,
        ]


class _FakeLLM:
    def __init__(self, reply: str = "Mocked architecture/code explanation.") -> None:
        self.reply = reply
        self.prompts: list[str] = []

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        self.prompts.append(prompt)
        return self.reply


class _FailingLLM:
    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        raise LLMError("Ollama offline")


def _build_indexed_pipeline() -> tuple[RAGPipeline, list[LoadedFile], list[CodeChunk]]:
    files = [
        LoadedFile(
            path="app/auth.py",
            content="def verify_token(token: str) -> bool:\n    return bool(token)\n",
            language="python",
            size=60,
            line_count=2,
        ),
        LoadedFile(
            path="app/config.py",
            content="class Settings:\n    debug: bool = False\n",
            language="python",
            size=40,
            line_count=2,
        ),
    ]
    chunks = chunk_repository(files)
    pipeline = RAGPipeline(
        retriever=RepositoryRetriever(
            embedder=_FakeEmbedder(),
            vector_store=ChromaVectorStore(ephemeral=True),
        )
    )
    pipeline.index_repository("demo/repo", chunks)
    return pipeline, files, chunks


def test_extract_references_deduplicates() -> None:
    """Duplicate chunk matches collapse into unique FileReference items."""
    match = StoredMatch(
        chunk_id="a:1-5:0",
        content="x = 1",
        file_path="a.py",
        language="python",
        start_line=1,
        end_line=5,
        symbol_name="foo",
        symbol_kind="function",
    )
    refs = RepositoryAnalyzer.extract_references([match, match])
    assert len(refs) == 1
    assert refs[0].format_location() == "a.py:1-5"


def test_ask_explain_symbol_and_find_files() -> None:
    """RepositoryAnalyzer answers Q&A, explains symbols, and locates relevant files."""
    pipeline, _, _ = _build_indexed_pipeline()
    analyzer = RepositoryAnalyzer(pipeline=pipeline, llm=_FakeLLM("`verify_token` validates auth."))

    qa = analyzer.ask_repository("demo/repo", "How does auth work?", top_k=1)
    assert "verify_token" in qa.answer
    assert qa.references[0].file_path == "app/auth.py"

    sym = analyzer.explain_symbol("demo/repo", "verify_token", top_k=1)
    assert "verify_token" in sym.question
    assert len(sym.references) == 1

    relevant = analyzer.find_relevant_files("demo/repo", "auth login", top_k=2)
    assert any(ref.file_path == "app/auth.py" for ref in relevant)


def test_explain_architecture_with_llm_and_fallback() -> None:
    """explain_architecture produces structural summary and falls back cleanly if LLM fails."""
    pipeline, files, chunks = _build_indexed_pipeline()

    analyzer = RepositoryAnalyzer(pipeline=pipeline, llm=_FakeLLM("Modular app/ package."))
    summary = analyzer.explain_architecture("demo/repo", files, chunks)
    assert summary.total_files == 2
    assert summary.top_directories == ["app"]
    assert summary.languages == {"python": 2}
    assert "Modular app/ package." in summary.overview

    offline_analyzer = RepositoryAnalyzer(pipeline=pipeline, llm=_FailingLLM())
    fallback = offline_analyzer.explain_architecture("demo/repo", files, chunks)
    assert "demo/repo" in fallback.overview
    assert "ollama serve" in fallback.overview


def test_issue_classifier_with_llm_and_heuristic_fallback() -> None:
    """IssueClassifier parses LLM JSON output and falls back to heuristics when offline."""
    pipeline, _, _ = _build_indexed_pipeline()
    issue_easy = GitHubIssue(
        number=42,
        title="Fix validation bug in config",
        body="Settings validation should reject negative top_k.",
        labels=["good first issue"],
        url="https://github.com/demo/repo/issues/42",
        comments=[IssueComment(author="maintainer", body="Check app/config.py")],
        comments_count=1,
    )
    issue_hard = GitHubIssue(
        number=99,
        title="Refactor async architecture for concurrency",
        body="Major refactor across modules to prevent race conditions.",
        labels=["architecture", "breaking"],
        url="https://github.com/demo/repo/issues/99",
        comments_count=8,
    )

    json_reply = (
        '```json\n{"difficulty": "beginner", "estimated_complexity": "Low", '
        '"required_skills": ["Python", "Unit testing"], '
        '"relevant_files": ["app/config.py"], '
        '"rationale": "Isolated validation change.", '
        '"suggested_starting_point": "Add a Pydantic validator in app/config.py."}\n```'
    )
    llm_classifier = IssueClassifier(pipeline=pipeline, llm=_FakeLLM(json_reply))
    analysis = llm_classifier.classify_issue("demo/repo", issue_easy)
    assert analysis.difficulty == DifficultyLevel.BEGINNER
    assert analysis.estimated_complexity == "Low"
    assert analysis.relevant_files == ["app/config.py"]
    assert "Pydantic validator" in analysis.suggested_starting_point

    offline_classifier = IssueClassifier(pipeline=pipeline, llm=_FailingLLM())
    beginner_only = offline_classifier.classify_issues(
        "demo/repo",
        [issue_easy, issue_hard],
        level=DifficultyLevel.BEGINNER,
    )
    assert [item.issue_number for item in beginner_only] == [42]

    hard_analysis = offline_classifier.classify_issue("demo/repo", issue_hard)
    assert hard_analysis.difficulty == DifficultyLevel.ADVANCED
    assert hard_analysis.estimated_complexity == "High"
