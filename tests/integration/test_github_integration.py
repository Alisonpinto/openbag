"""Integration tests for GitHub repository/issue retrieval (mocked and optional live)."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from github import GithubException

from openbag.config import DeveloperProfile, DifficultyLevel
from openbag.github import (
    GitHubServiceError,
    fetch_github_repository,
    fetch_issue_detail,
    fetch_open_issues,
    list_github_repository_files,
)
from openbag.intelligence import IssueClassifier
from openbag.llm import LLMError
from openbag.rag import RAGPipeline, RepositoryRetriever
from openbag.recommendations import RecommendationEngine
from openbag.vectorstore import ChromaVectorStore

from .conftest import DeterministicEmbedder


@pytest.mark.integration
def test_mocked_github_full_workflow_and_error_handling() -> None:
    """Tests mocked GitHub metadata, files, PR exclusion, classification, and API errors."""
    pr_obj = SimpleNamespace(
        number=1,
        title="PR ignored",
        body="",
        state="open",
        labels=[],
        html_url="https://github.com/octocat/Hello-World/pull/1",
        user=SimpleNamespace(login="dev"),
        comments=0,
        pull_request=object(),
    )
    issue_obj = SimpleNamespace(
        number=42,
        title="Fix Python config validation",
        body="Ensure retrieval_top_k > 0.",
        state="open",
        labels=[SimpleNamespace(name="good first issue")],
        html_url="https://github.com/octocat/Hello-World/issues/42",
        user=SimpleNamespace(login="alice"),
        comments=1,
        pull_request=None,
    )
    issue_obj.get_comments = lambda: [
        SimpleNamespace(
            user=SimpleNamespace(login="bob"),
            body="Check config.py",
            created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )
    ]

    mock_repo = MagicMock()
    mock_repo.full_name = "octocat/Hello-World"
    mock_repo.description = "Sample repo"
    mock_repo.default_branch = "main"
    mock_repo.language = "Python"
    mock_repo.stargazers_count = 50
    mock_repo.open_issues_count = 2
    mock_repo.html_url = "https://github.com/octocat/Hello-World"
    mock_repo.get_languages.return_value = {"Python": 1000}
    mock_repo.get_git_tree.return_value = SimpleNamespace(
        tree=[SimpleNamespace(type="blob", path="config.py", size=100, sha="abc")]
    )
    mock_repo.get_issues.return_value = [pr_obj, issue_obj]
    mock_repo.get_issue.return_value = issue_obj

    client = MagicMock()
    client.get_repo.return_value = mock_repo

    meta = fetch_github_repository("octocat/Hello-World", client=client)
    files = list_github_repository_files("octocat/Hello-World", client=client)
    issues = fetch_open_issues("octocat/Hello-World", client=client)
    detail = fetch_issue_detail("octocat/Hello-World", 42, client=client)

    assert meta.full_name == "octocat/Hello-World"
    assert [f.path for f in files] == ["config.py"]
    assert [i.number for i in issues] == [42]
    assert detail.comments[0].author == "bob"

    class _OfflineLLM:
        def generate(self, prompt: str, system_prompt: str | None = None) -> str:
            raise LLMError("offline")

    pipeline = RAGPipeline(
        retriever=RepositoryRetriever(
            embedder=DeterministicEmbedder(),
            vector_store=ChromaVectorStore(ephemeral=True),
        )
    )
    analyses = IssueClassifier(pipeline=pipeline, llm=_OfflineLLM()).classify_issues(
        "octocat/Hello-World", issues
    )
    recs = RecommendationEngine(
        profile=DeveloperProfile(languages=["Python"], experience=DifficultyLevel.BEGINNER)
    ).recommend(analyses, repo_language=meta.language)
    assert len(recs) == 1
    assert recs[0].issue_number == 42

    # Error translation: 401, 403, 404
    for status, expected in (
        (401, "authentication failed"),
        (403, "rate-limited"),
        (404, "Not found"),
    ):
        err_client = MagicMock()
        err_client.get_repo.side_effect = GithubException(status, {"message": "err"}, None)
        with pytest.raises(GitHubServiceError, match=expected):
            fetch_github_repository("octocat/missing", client=err_client)


@pytest.mark.integration
@pytest.mark.live
@pytest.mark.github
def test_live_github_public_repo_readonly() -> None:
    """Optional read-only live GitHub API check; skips when network/rate-limit blocks."""
    repo_slug = os.environ.get("OPENBAG_TEST_GITHUB_REPO", "octocat/Hello-World")
    try:
        meta = fetch_github_repository(repo_slug)
        files = list_github_repository_files(repo_slug, ref=meta.default_branch)
        issues = fetch_open_issues(repo_slug, limit=3)
    except (GitHubServiceError, Exception) as exc:
        pytest.skip(f"Live GitHub test skipped ({exc})")

    assert meta.full_name.lower() == repo_slug.lower()
    assert len(files) >= 1
    assert isinstance(issues, list)
