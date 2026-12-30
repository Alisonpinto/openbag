"""GitHub API client and strict URL parsing helpers."""

from __future__ import annotations

import re
from urllib.parse import urlparse

from github import Auth, Github, GithubException

from openbag.config import get_settings
from openbag.security import redact_secrets

_VALID_GITHUB_NAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")


class GitHubServiceError(RuntimeError):
    """Raised when a GitHub API or repository parsing operation fails."""


def _validate_owner_repo(owner: str, repo: str) -> str:
    cleaned_repo = repo.removesuffix(".git")
    if (
        not owner
        or not cleaned_repo
        or ".." in owner
        or ".." in cleaned_repo
        or not _VALID_GITHUB_NAME_RE.match(owner)
        or not _VALID_GITHUB_NAME_RE.match(cleaned_repo)
    ):
        raise GitHubServiceError("Invalid GitHub owner or repository name.")
    return f"{owner}/{cleaned_repo}"


def parse_github_repo_url(target: str) -> str:
    """Parse and validate a GitHub HTTPS/SSH URL or `owner/repo` slug into `owner/repo`."""
    cleaned = target.strip()
    if not cleaned:
        raise GitHubServiceError("Repository target cannot be empty.")

    # Reject local filesystem paths early
    if cleaned.startswith(("/", "./", "../", "~/", "~\\", "\\")) or (
        len(cleaned) >= 2 and cleaned[1] == ":" and cleaned[0].isalpha()
    ):
        raise GitHubServiceError("Local filesystem path is not a valid GitHub repository URL.")

    # Allow direct owner/repo slugs without scheme
    if "://" not in cleaned and not cleaned.startswith("git@"):
        if "@" in cleaned or ":" in cleaned or "\\" in cleaned or " " in cleaned:
            raise GitHubServiceError("Invalid GitHub repository target.")
        parts = [p for p in cleaned.strip("/").split("/") if p]
        if len(parts) == 2:
            return _validate_owner_repo(parts[0], parts[1])
        raise GitHubServiceError("Invalid GitHub repository target.")

    # Handle SSH remote URLs like git@github.com:owner/repo.git
    if cleaned.startswith("git@"):
        if not cleaned.startswith("git@github.com:"):
            raise GitHubServiceError("Unsupported SSH host; only github.com is supported.")
        path_part = cleaned.removeprefix("git@github.com:").strip("/")
        parts = [p for p in path_part.split("/") if p]
        if len(parts) == 2:
            return _validate_owner_repo(parts[0], parts[1])
        raise GitHubServiceError("Invalid GitHub SSH repository URL.")

    parsed = urlparse(cleaned)
    if parsed.username or parsed.password:
        raise GitHubServiceError("GitHub URL must not contain embedded credentials.")
    if parsed.port is not None:
        raise GitHubServiceError("GitHub URL must not specify a custom port.")
    if parsed.scheme not in {"http", "https"}:
        raise GitHubServiceError(f"Unsupported URL scheme '{parsed.scheme}'. Use https://.")
    if (parsed.hostname or "").lower() != "github.com":
        raise GitHubServiceError("Only github.com repository URLs are supported.")

    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) < 2:
        raise GitHubServiceError("GitHub URL must include owner and repository.")

    return _validate_owner_repo(parts[0], parts[1])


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
    """Convert PyGithub exceptions into concise, secret-redacted user-facing errors."""
    safe_context = redact_secrets(context)
    status = getattr(exc, "status", None)
    if status == 404:
        return GitHubServiceError(f"Not found on GitHub ({safe_context}).")
    if status == 401:
        return GitHubServiceError("GitHub authentication failed. Check OPENBAG_GITHUB_TOKEN.")
    if status == 403:
        return GitHubServiceError(
            "GitHub API access forbidden or rate-limited. "
            "Configure OPENBAG_GITHUB_TOKEN for higher limits."
        )
    safe_detail = redact_secrets(str(exc))
    return GitHubServiceError(f"GitHub API error ({safe_context}): {safe_detail}")
