"""GitHub and local Git repository metadata and file listing."""

from __future__ import annotations

from pathlib import Path

from git import InvalidGitRepositoryError, NoSuchPathError, Repo
from github import Github, GithubException
from pydantic import BaseModel, Field

from openbag.github.client import (
    GitHubServiceError,
    create_github_client,
    parse_github_repo_url,
    translate_github_exception,
)


class RepositoryMetadata(BaseModel):
    """Unified metadata for a GitHub or local Git repository."""

    full_name: str
    description: str = ""
    default_branch: str = "main"
    language: str | None = None
    languages: dict[str, int] = Field(default_factory=dict)
    stars: int = 0
    open_issues_count: int = 0
    url: str = ""
    is_local: bool = False
    local_path: Path | None = None
    github_slug: str | None = None


class RepositoryFile(BaseModel):
    """Represents a file entry inside a repository."""

    path: str
    size: int = 0
    sha: str | None = None


def extract_github_slug_from_remote(remote_url: str) -> str | None:
    """Extract `owner/repo` from a Git remote URL if it points to GitHub."""
    try:
        return parse_github_repo_url(remote_url)
    except GitHubServiceError:
        return None


def fetch_github_repository(
    repo_slug_or_url: str,
    client: Github | None = None,
) -> RepositoryMetadata:
    """Fetch repository metadata from GitHub."""
    slug = parse_github_repo_url(repo_slug_or_url)
    gh = client or create_github_client()
    try:
        repo = gh.get_repo(slug)
        languages = repo.get_languages()
    except GithubException as exc:
        raise translate_github_exception(exc, slug) from exc

    return RepositoryMetadata(
        full_name=repo.full_name,
        description=repo.description or "",
        default_branch=repo.default_branch or "main",
        language=repo.language,
        languages=languages,
        stars=repo.stargazers_count,
        open_issues_count=repo.open_issues_count,
        url=repo.html_url,
        is_local=False,
        github_slug=repo.full_name,
    )


def list_github_repository_files(
    repo_slug_or_url: str,
    client: Github | None = None,
    ref: str | None = None,
) -> list[RepositoryFile]:
    """List all blob files in a GitHub repository using its Git tree."""
    slug = parse_github_repo_url(repo_slug_or_url)
    gh = client or create_github_client()
    try:
        repo = gh.get_repo(slug)
        target_ref = ref or repo.default_branch or "main"
        tree = repo.get_git_tree(target_ref, recursive=True)
    except GithubException as exc:
        raise translate_github_exception(exc, slug) from exc

    return [
        RepositoryFile(path=item.path, size=item.size or 0, sha=item.sha)
        for item in tree.tree
        if item.type == "blob"
    ]


def load_local_git_repository(path: Path) -> RepositoryMetadata:
    """Load metadata from a local Git repository."""
    try:
        repo = Repo(path, search_parent_directories=True)
    except (InvalidGitRepositoryError, NoSuchPathError) as exc:
        raise GitHubServiceError(f"'{path}' is not a valid Git repository.") from exc

    root = Path(repo.working_tree_dir or path).resolve()
    branch = "HEAD (detached)" if repo.head.is_detached else repo.active_branch.name

    remote_url = ""
    github_slug: str | None = None
    if repo.remotes:
        origin = repo.remotes.origin if "origin" in repo.remotes else repo.remotes[0]
        remote_url = origin.url
        github_slug = extract_github_slug_from_remote(remote_url)

    return RepositoryMetadata(
        full_name=github_slug or root.name,
        description="Local Git repository",
        default_branch=branch,
        url=remote_url,
        is_local=True,
        local_path=root,
        github_slug=github_slug,
    )


def list_local_git_files(path: Path) -> list[RepositoryFile]:
    """List tracked files in a local Git repository."""
    try:
        repo = Repo(path, search_parent_directories=True)
    except (InvalidGitRepositoryError, NoSuchPathError) as exc:
        raise GitHubServiceError(f"'{path}' is not a valid Git repository.") from exc

    root = Path(repo.working_tree_dir or path).resolve()
    raw_output = repo.git.ls_files()
    files: list[RepositoryFile] = []

    for rel_path in raw_output.splitlines():
        if not rel_path:
            continue
        full_path = root / rel_path
        size = full_path.stat().st_size if full_path.is_file() else 0
        files.append(RepositoryFile(path=rel_path, size=size))

    return files


def search_github_repositories(
    languages: list[str] | None = None,
    limit: int = 5,
    client: Github | None = None,
) -> list[RepositoryMetadata]:
    """Search public GitHub repositories with good-first-issues matching languages."""
    gh = client or create_github_client()
    query_parts = ["good-first-issues:>0", "archived:false"]
    if languages:
        query_parts.append(f"language:{languages[0]}")
    query = " ".join(query_parts)

    try:
        results = gh.search_repositories(query=query, sort="stars", order="desc")
        repos: list[RepositoryMetadata] = []
        for repo in results:
            repos.append(
                RepositoryMetadata(
                    full_name=repo.full_name,
                    description=repo.description or "",
                    default_branch=repo.default_branch or "main",
                    language=repo.language,
                    stars=repo.stargazers_count,
                    open_issues_count=repo.open_issues_count,
                    url=repo.html_url,
                    is_local=False,
                    github_slug=repo.full_name,
                )
            )
            if len(repos) >= limit:
                break
        return repos
    except GithubException as exc:
        raise translate_github_exception(exc, f"search:{query}") from exc
    except Exception as exc:
        raise GitHubServiceError(f"GitHub search failed: {exc}") from exc
