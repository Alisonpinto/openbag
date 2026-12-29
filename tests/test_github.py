"""Tests for GitHub API and local Git repository integration."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from git import Repo

from openbag.github import (
    GitHubServiceError,
    fetch_github_repository,
    fetch_issue_detail,
    fetch_open_issues,
    list_github_repository_files,
    list_local_git_files,
    load_local_git_repository,
    parse_github_repo_url,
)


def test_parse_github_repo_url_variants() -> None:
    """Supports HTTPS URLs, .git suffixes, SSH remotes, and owner/repo slugs."""
    assert parse_github_repo_url("https://github.com/octocat/Hello-World") == "octocat/Hello-World"
    assert (
        parse_github_repo_url("https://github.com/octocat/Hello-World.git") == "octocat/Hello-World"
    )
    assert parse_github_repo_url("git@github.com:octocat/Hello-World.git") == "octocat/Hello-World"
    assert parse_github_repo_url("octocat/Hello-World") == "octocat/Hello-World"

    with pytest.raises(GitHubServiceError):
        parse_github_repo_url("https://gitlab.com/octocat/Hello-World")

    with pytest.raises(GitHubServiceError):
        parse_github_repo_url("not-a-repo")


def test_fetch_github_repository_and_files() -> None:
    """Fetches metadata and blob file entries from a mocked PyGithub client."""
    mock_repo = MagicMock()
    mock_repo.full_name = "octocat/Hello-World"
    mock_repo.description = "Sample repository"
    mock_repo.default_branch = "main"
    mock_repo.language = "Python"
    mock_repo.stargazers_count = 42
    mock_repo.open_issues_count = 3
    mock_repo.html_url = "https://github.com/octocat/Hello-World"
    mock_repo.get_languages.return_value = {"Python": 1200}
    mock_repo.get_git_tree.return_value = SimpleNamespace(
        tree=[
            SimpleNamespace(type="tree", path="src", size=0, sha="dir1"),
            SimpleNamespace(type="blob", path="README.md", size=120, sha="sha1"),
            SimpleNamespace(type="blob", path="src/app.py", size=450, sha="sha2"),
        ]
    )

    mock_client = MagicMock()
    mock_client.get_repo.return_value = mock_repo

    meta = fetch_github_repository("https://github.com/octocat/Hello-World", client=mock_client)
    files = list_github_repository_files("octocat/Hello-World", client=mock_client)

    assert meta.full_name == "octocat/Hello-World"
    assert meta.stars == 42
    assert meta.languages == {"Python": 1200}
    assert [f.path for f in files] == ["README.md", "src/app.py"]


def test_fetch_open_issues_filters_pull_requests() -> None:
    """Open issues exclude pull requests and issue detail loads comments."""
    pr_item = SimpleNamespace(
        number=10,
        title="PR should be ignored",
        body="",
        state="open",
        labels=[],
        html_url="https://github.com/octocat/Hello-World/pull/10",
        user=SimpleNamespace(login="dev"),
        comments=0,
        pull_request=object(),
    )
    issue_item = SimpleNamespace(
        number=42,
        title="Fix CLI help text",
        body="Clarify usage example.",
        state="open",
        labels=[SimpleNamespace(name="good first issue")],
        html_url="https://github.com/octocat/Hello-World/issues/42",
        user=SimpleNamespace(login="alice"),
        comments=1,
        pull_request=None,
    )
    issue_item.get_comments = lambda: [
        SimpleNamespace(
            user=SimpleNamespace(login="bob"),
            body="Happy to help!",
            created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )
    ]

    mock_repo = MagicMock()
    mock_repo.get_issues.return_value = [pr_item, issue_item]
    mock_repo.get_issue.return_value = issue_item

    mock_client = MagicMock()
    mock_client.get_repo.return_value = mock_repo

    issues = fetch_open_issues("octocat/Hello-World", client=mock_client, limit=10)
    assert len(issues) == 1
    assert issues[0].number == 42
    assert issues[0].labels == ["good first issue"]

    detail = fetch_issue_detail("octocat/Hello-World", 42, client=mock_client)
    assert detail.number == 42
    assert len(detail.comments) == 1
    assert detail.comments[0].author == "bob"


def test_local_git_repository_loading(tmp_path: Path) -> None:
    """Loads metadata and tracked files from a local Git repository."""
    repo = Repo.init(tmp_path)
    sample_file = tmp_path / "hello.py"
    sample_file.write_text("print('hello')\n", encoding="utf-8")
    repo.index.add(["hello.py"])
    repo.create_remote("origin", "https://github.com/octocat/Hello-World.git")

    meta = load_local_git_repository(tmp_path)
    files = list_local_git_files(tmp_path)

    assert meta.is_local is True
    assert meta.github_slug == "octocat/Hello-World"
    assert [f.path for f in files] == ["hello.py"]
    assert files[0].size > 0
