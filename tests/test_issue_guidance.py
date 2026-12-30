"""Tests for Issue #8 detailed, evidence-grounded GitHub issue guidance."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from openbag.github import GitHubIssue, IssueComment
from openbag.intelligence import IssueGuidanceGenerator, format_issue_guidance_markdown
from openbag.llm import LLMError
from openbag.main import app
from openbag.rag import RAGPipeline, RepositoryRetriever
from openbag.repository import LoadedFile, chunk_repository
from openbag.vectorstore import ChromaVectorStore


class _KeywordEmbedder:
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        low = query.lower()
        return [float("auth" in low or "token" in low or "verify_token" in low), 0.1]


class _FakeLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        return self.reply


class _OfflineLLM:
    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        raise LLMError("Ollama offline")


def _sample_files() -> list[LoadedFile]:
    auth_code = (
        "def verify_token(token: str) -> bool:\n"
        "    if not token:\n"
        "        return False\n"
        "    return token.startswith('ok_')\n"
    )
    test_code = "def test_verify_token():\n    assert True\n"
    return [
        LoadedFile(
            path="src/auth.py",
            content=auth_code,
            language="python",
            size=len(auth_code),
            line_count=4,
        ),
        LoadedFile(
            path="tests/test_auth.py",
            content=test_code,
            language="python",
            size=len(test_code),
            line_count=2,
        ),
        LoadedFile(
            path="pyproject.toml",
            content='[project]\nname = "demo"\ndependencies = ["fastapi"]\n',
            language="toml",
            size=48,
            line_count=3,
        ),
    ]


def test_detailed_issue_guidance_with_rag_symbols_and_tests() -> None:
    """Generates grounded explanation, files, symbols, skills, plan, and test suggestions."""
    files = _sample_files()
    chunks = chunk_repository(files)
    pipeline = RAGPipeline(
        retriever=RepositoryRetriever(
            embedder=_KeywordEmbedder(),
            vector_store=ChromaVectorStore(ephemeral=True),
        )
    )
    pipeline.index_repository("demo/repo", chunks)

    issue = GitHubIssue(
        number=42,
        title="Fix verify_token empty string handling",
        body="When auth token is whitespace, verify_token should return False.",
        labels=["bug", "good first issue"],
        url="https://github.com/demo/repo/issues/42",
        comments=[IssueComment(author="maintainer", body="Check src/auth.py")],
        comments_count=1,
    )

    ai_reply = (
        '{"summary": "verify_token should reject whitespace tokens.", '
        '"current_behavior": "Only checks `if not token`.", '
        '"expected_behavior": "Strip whitespace before validating.", '
        '"why_it_matters": "Prevents invalid blank tokens from passing."}'
    )
    gen = IssueGuidanceGenerator(pipeline=pipeline, llm=_FakeLLM(ai_reply))
    guidance = gen.generate("demo/repo", issue, loaded_files=files, use_llm=True)

    assert guidance.explanation.source == "ai"
    assert "whitespace" in guidance.explanation.summary
    assert any(rf.path == "src/auth.py" for rf in guidance.relevant_files)
    assert all(rf.path in {f.path for f in files} for rf in guidance.relevant_files)
    assert any(sym.name == "verify_token" for sym in guidance.relevant_symbols)
    assert "tests/test_auth.py" in guidance.existing_test_files
    assert any(s.name == "Python" and s.level == "required" for s in guidance.required_skills)
    assert any(
        t.target_file == "tests/test_auth.py" and t.is_existing_file
        for t in guidance.test_suggestions
    )
    assert len(guidance.implementation_plan) >= 4

    md = format_issue_guidance_markdown(guidance)
    assert "# Issue #42: Fix verify_token empty string handling" in md
    assert "## 3. Likely Functions and Classes" in md
    assert "`verify_token`" in md


def test_issue_guidance_offline_fallback_and_edge_cases() -> None:
    """Handles offline Ollama, empty descriptions, closed issues, PRs, and missing context."""
    pipeline = RAGPipeline(
        retriever=RepositoryRetriever(
            embedder=_KeywordEmbedder(),
            vector_store=ChromaVectorStore(ephemeral=True),
        )
    )
    gen = IssueGuidanceGenerator(pipeline=pipeline, llm=_OfflineLLM())

    edge_issue = GitHubIssue(
        number=7,
        title="Update config validation",
        body="",
        state="closed",
        is_pull_request=True,
    )
    guidance = gen.generate("empty/repo", edge_issue, loaded_files=[], use_llm=True)

    assert guidance.explanation.source == "deterministic"
    assert guidance.relevant_files == []
    assert any("pull request" in u for u in guidance.uncertainties)
    assert any("closed" in u for u in guidance.uncertainties)
    assert any("description is empty" in u for u in guidance.uncertainties)
    assert any("not indexed" in u for u in guidance.uncertainties)
    assert all(not t.is_existing_file for t in guidance.test_suggestions)


def test_cli_explain_issue_markdown_and_no_ai(monkeypatch, tmp_path: Path) -> None:
    """`openbag explain-issue` supports --no-ai, --format markdown, and --output."""
    sample_issue = GitHubIssue(
        number=42,
        title="Add config validation",
        body="Validate retrieval_top_k > 0.",
        labels=["good first issue"],
        url="https://github.com/octocat/Hello-World/issues/42",
        author="alice",
        comments_count=1,
    )
    monkeypatch.setattr(
        "openbag.cli.commands.fetch_issue_detail",
        lambda slug, number: sample_issue,
    )
    monkeypatch.setattr(
        "openbag.cli.commands.RAGPipeline.retrieve_context",
        lambda self, repo_name, query, top_k=6: [],
    )

    out_file = tmp_path / "issue-guide.md"
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "explain-issue",
            "42",
            "--repo",
            "octocat/Hello-World",
            "--no-ai",
            "--format",
            "markdown",
            "--output",
            str(out_file),
        ],
    )
    assert res.exit_code == 0
    assert out_file.is_file()
    md = out_file.read_text(encoding="utf-8")
    assert "# Issue #42: Add config validation" in md
    assert "Suggested Implementation Plan" in md
