"""GitHub and local Git integration for OpenBag."""

from openbag.github.client import GitHubServiceError, create_github_client, parse_github_repo_url
from openbag.github.issues import GitHubIssue, IssueComment, fetch_issue_detail, fetch_open_issues
from openbag.github.repositories import (
    RepositoryFile,
    RepositoryMetadata,
    extract_github_slug_from_remote,
    fetch_github_repository,
    list_github_repository_files,
    list_local_git_files,
    load_local_git_repository,
    search_github_repositories,
)

__all__ = [
    "GitHubIssue",
    "GitHubServiceError",
    "IssueComment",
    "RepositoryFile",
    "RepositoryMetadata",
    "create_github_client",
    "extract_github_slug_from_remote",
    "fetch_github_repository",
    "fetch_issue_detail",
    "fetch_open_issues",
    "list_github_repository_files",
    "list_local_git_files",
    "load_local_git_repository",
    "parse_github_repo_url",
    "search_github_repositories",
]
