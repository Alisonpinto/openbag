"""Repository file loading, filtering, and language detection."""

from __future__ import annotations

from pathlib import Path

from github import Github, GithubException
from pydantic import BaseModel

from openbag.config import get_settings
from openbag.github.client import (
    create_github_client,
    parse_github_repo_url,
    translate_github_exception,
)
from openbag.github.repositories import list_github_repository_files, list_local_git_files
from openbag.security import is_sensitive_file

DEFAULT_IGNORED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "env",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "dist",
        "build",
        ".eggs",
        ".openbag",
        "chroma_db",
        "target",
        "coverage",
    }
)

DEFAULT_IGNORED_EXTENSIONS = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".svg",
        ".ico",
        ".webp",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".whl",
        ".pyc",
        ".pyo",
        ".so",
        ".dll",
        ".exe",
        ".bin",
        ".lock",
        ".db",
        ".sqlite",
        ".woff",
        ".woff2",
        ".ttf",
    }
)

EXTENSION_LANGUAGE_MAP: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".md": "markdown",
    ".markdown": "markdown",
    ".json": "json",
    ".toml": "toml",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".sh": "bash",
    ".bash": "bash",
    ".zsh": "bash",
    ".rs": "rust",
    ".go": "go",
    ".java": "java",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".html": "html",
    ".css": "css",
    ".sql": "sql",
    ".txt": "text",
}

SPECIAL_FILENAMES: dict[str, str] = {
    "Dockerfile": "dockerfile",
    "Makefile": "makefile",
    "README": "text",
    "LICENSE": "text",
}


class LoadedFile(BaseModel):
    """Source or documentation file loaded with its text content and metadata."""

    path: str
    content: str
    language: str
    size: int
    line_count: int


def detect_language(path: str) -> str:
    """Identify the programming or markup language from a file path."""
    file_path = Path(path)
    if file_path.name in SPECIAL_FILENAMES:
        return SPECIAL_FILENAMES[file_path.name]
    return EXTENSION_LANGUAGE_MAP.get(file_path.suffix.lower(), "unknown")


def should_ignore_file(path: str, size: int = 0, max_file_size_kb: int = 512) -> bool:
    """Return True if a file is sensitive, ignored, binary, or oversized."""
    sensitive, _ = is_sensitive_file(path)
    if sensitive:
        return True

    file_path = Path(path)
    if any(part in DEFAULT_IGNORED_DIRS for part in file_path.parts[:-1]):
        return True

    name_lower = file_path.name.lower()
    if name_lower.endswith((".min.js", ".min.css")):
        return True

    if file_path.suffix.lower() in DEFAULT_IGNORED_EXTENSIONS:
        return True

    if size > max_file_size_kb * 1024:
        return True

    return False


def count_sensitive_exclusions(paths: list[str]) -> int:
    """Count how many candidate paths are excluded by the sensitive-file policy."""
    return sum(1 for p in paths if is_sensitive_file(p)[0])


def _is_text_content(raw_bytes: bytes) -> bool:
    """Reject binary payloads containing null bytes."""
    return b"\x00" not in raw_bytes


def load_local_repository_files(
    repo_path: Path,
    max_file_size_kb: int | None = None,
) -> list[LoadedFile]:
    """Load and filter text files from a local Git repository."""
    limit_kb = max_file_size_kb or get_settings().max_file_size_kb
    git_files = list_local_git_files(repo_path)
    root = repo_path.resolve()
    loaded: list[LoadedFile] = []

    for entry in git_files:
        if should_ignore_file(entry.path, entry.size, limit_kb):
            continue
        full_path = root / entry.path
        if not full_path.is_file():
            continue
        raw_bytes = full_path.read_bytes()
        if not _is_text_content(raw_bytes):
            continue
        text = raw_bytes.decode("utf-8", errors="ignore")
        if not text.strip():
            continue
        loaded.append(
            LoadedFile(
                path=entry.path,
                content=text,
                language=detect_language(entry.path),
                size=len(raw_bytes),
                line_count=len(text.splitlines()),
            )
        )

    return loaded


def load_github_repository_files(
    repo_slug_or_url: str,
    client: Github | None = None,
    ref: str | None = None,
    max_file_size_kb: int | None = None,
) -> list[LoadedFile]:
    """Load and filter text files from a GitHub repository."""
    limit_kb = max_file_size_kb or get_settings().max_file_size_kb
    slug = parse_github_repo_url(repo_slug_or_url)
    gh = client or create_github_client()
    entries = list_github_repository_files(slug, client=gh, ref=ref)

    try:
        repo = gh.get_repo(slug)
        target_ref = ref or repo.default_branch or "main"
        loaded: list[LoadedFile] = []
        for entry in entries:
            if should_ignore_file(entry.path, entry.size, limit_kb):
                continue
            content_file = repo.get_contents(entry.path, ref=target_ref)
            if isinstance(content_file, list):
                continue
            raw_bytes = content_file.decoded_content
            if not _is_text_content(raw_bytes):
                continue
            text = raw_bytes.decode("utf-8", errors="ignore")
            if not text.strip():
                continue
            loaded.append(
                LoadedFile(
                    path=entry.path,
                    content=text,
                    language=detect_language(entry.path),
                    size=len(raw_bytes),
                    line_count=len(text.splitlines()),
                )
            )
        return loaded
    except GithubException as exc:
        raise translate_github_exception(exc, slug) from exc
