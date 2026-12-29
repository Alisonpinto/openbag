"""GitHub API client and URL parsing helpers."""

from __future__ import annotations

from urllib.parse import urlparse

from github import Auth, Github, GithubException

from openbag.config import get_settings


class GitHubServiceError(RuntimeError):
    """Raised when a GitHub API or repository parsing operation fails."""


def parse_github_repo_url(target: str) -> str:
    """Parse a GitHub URL or `owner/repo` slug into `owner/repo`."""
    cleaned = target.strip()
    if not cleaned:
        raise GitHubServiceError("Repository target cannot be empty.")

    # Allow direct owner/repo slugs without scheme
    if "://" not in cleaned and not cleaned.startswith("git@"):
        parts = [p for p in cleaned.strip("/").split("/") if p]
        if len(parts) == 2:
            owner, repo = parts
            return f"{owner}/{repo.removesuffix('.git')}"
        raise GitHubServiceError(f"Invalid GitHub repository target: '{target}'.")

    # Handle SSH remote URLs like git@github.com:owner/repo.git
    if cleaned.startswith("git@github.com:"):
        path_part = cleaned.removeprefix("git@github.com:").strip("/")
        parts = [p for p in path_part.split("/") if p]
        if len(parts) >= 2:
            return f"{parts[0]}/{parts[1].removesuffix('.git')}"
        raise GitHubServiceError(f"Invalid GitHub SSH URL: '{target}'.")

    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or parsed.netloc.lower() != "github.com":
        raise GitHubServiceError(f"Invalid GitHub repository URL: '{target}'.")

    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) < 2:
        raise GitHubServiceError(f"GitHub URL must include owner and repository: '{target}'.")

    owner, repo = parts[0], parts[1].removesuffix(".git")
    return f"{owner}/{repo}"


def create_github_client(token: str | None = None) -> Github:
    """Create a PyGithub client using an explicit token, settings token, or anonymous access."""
    resolved_token = token
    if resolved_token is None:
        settings_token = get_settings().github_token
        if settings_token is not None:
            resolved_token = settings_token.get_secret_value() or None

    if resolved_token:
        return Github(auth=Auth.Token(resolved_token))
    return Github()


def translate_github_exception(exc: GithubException, context: str) -> GitHubServiceError:
    """Convert PyGithub exceptions into concise user-facing errors."""
    status = getattr(exc, "status", None)
    if status == 404:
        return GitHubServiceError(f"Not found on GitHub ({context}).")
    if status == 401:
        return GitHubServiceError("GitHub authentication failed. Check OPENBAG_GITHUB_TOKEN.")
    if status == 403:
        return GitHubServiceError(
            "GitHub API access forbidden or rate-limited. "
            "Configure OPENBAG_GITHUB_TOKEN for higher limits."
        )
    return GitHubServiceError(f"GitHub API error ({context}): {exc}")
