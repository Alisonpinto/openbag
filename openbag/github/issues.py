"""GitHub issue retrieval and formatting models."""

from __future__ import annotations

from github import Github, GithubException
from pydantic import BaseModel, Field

from openbag.github.client import (
    create_github_client,
    parse_github_repo_url,
    translate_github_exception,
)


class IssueComment(BaseModel):
    """A comment on a GitHub issue."""

    author: str
    body: str
    created_at: str | None = None


class GitHubIssue(BaseModel):
    """Normalized GitHub issue representation."""

    number: int
    title: str
    body: str = ""
    state: str = "open"
    labels: list[str] = Field(default_factory=list)
    url: str = ""
    author: str | None = None
    comments_count: int = 0
    is_pull_request: bool = False
    comments: list[IssueComment] = Field(default_factory=list)


def fetch_open_issues(
    repo_slug_or_url: str,
    client: Github | None = None,
    limit: int = 20,
) -> list[GitHubIssue]:
    """Fetch open issues (excluding pull requests) for a GitHub repository."""
    slug = parse_github_repo_url(repo_slug_or_url)
    gh = client or create_github_client()
    try:
        repo = gh.get_repo(slug)
        raw_issues = repo.get_issues(state="open")
        results: list[GitHubIssue] = []
        for issue in raw_issues:
            if issue.pull_request is not None:
                continue
            results.append(
                GitHubIssue(
                    number=issue.number,
                    title=issue.title,
                    body=issue.body or "",
                    state=issue.state,
                    labels=[label.name for label in issue.labels],
                    url=issue.html_url,
                    author=issue.user.login if issue.user else None,
                    comments_count=issue.comments,
                )
            )
            if len(results) >= limit:
                break
        return results
    except GithubException as exc:
        raise translate_github_exception(exc, slug) from exc


def fetch_issue_detail(
    repo_slug_or_url: str,
    issue_number: int,
    client: Github | None = None,
    max_comments: int = 10,
) -> GitHubIssue:
    """Fetch a single GitHub issue and up to `max_comments` discussion comments."""
    slug = parse_github_repo_url(repo_slug_or_url)
    gh = client or create_github_client()
    try:
        repo = gh.get_repo(slug)
        issue = repo.get_issue(number=issue_number)
        comments: list[IssueComment] = []
        for comment in issue.get_comments():
            comments.append(
                IssueComment(
                    author=comment.user.login if comment.user else "unknown",
                    body=comment.body or "",
                    created_at=comment.created_at.isoformat() if comment.created_at else None,
                )
            )
            if len(comments) >= max_comments:
                break
    except GithubException as exc:
        raise translate_github_exception(exc, f"{slug}#{issue_number}") from exc

    return GitHubIssue(
        number=issue.number,
        title=issue.title,
        body=issue.body or "",
        state=issue.state,
        labels=[label.name for label in issue.labels],
        url=issue.html_url,
        author=issue.user.login if issue.user else None,
        comments_count=issue.comments,
        is_pull_request=issue.pull_request is not None,
        comments=comments,
    )
