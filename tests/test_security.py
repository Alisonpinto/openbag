"""Tests for Issue #14 security, secret redaction, URL validation, and file exclusions."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import httpx
import pytest
from git import Repo
from github import GithubException

from openbag.github import GitHubServiceError, parse_github_repo_url
from openbag.github.client import translate_github_exception
from openbag.llm import LLMError, OllamaClient
from openbag.rag import RAGPipeline, RepositoryRetriever
from openbag.repository import chunk_repository, load_local_repository_files
from openbag.security import SanitizingLogFilter, is_sensitive_file, redact_secrets
from openbag.vectorstore import ChromaVectorStore


def test_secret_redaction_and_log_sanitisation() -> None:
    """Redacts GitHub tokens, Bearer headers, URL creds, and API keys from logs and errors."""
    raw = (
        "Failed with ghp_FakeToken1234567890, Bearer my_secret_bearer_token_123, "
        "https://user:pass123@github.com/a/b, OPENBAG_GITHUB_TOKEN=tok_abc123"
    )
    redacted = redact_secrets(raw)
    assert "ghp_FakeToken1234567890" not in redacted
    assert "my_secret_bearer_token_123" not in redacted
    assert "pass123" not in redacted
    assert "tok_abc123" not in redacted
    assert "[REDACTED_GITHUB_TOKEN]" in redacted

    record = logging.LogRecord(
        name="openbag",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="Auth header Bearer %s",
        args=("secret_bearer_xyz_999",),
        exc_info=None,
    )
    SanitizingLogFilter().filter(record)
    formatted = record.getMessage()
    assert "secret_bearer_xyz_999" not in formatted
    assert "[REDACTED]" in formatted

    gh_err = translate_github_exception(
        GithubException(500, {"message": "token ghp_SecretTokenValue999"}, None),
        "https://user:pass@github.com/a/b",
    )
    assert "ghp_SecretTokenValue999" not in str(gh_err)
    assert "pass" not in str(gh_err)

    def http_err_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="Bad key sk-testsecretkey1234567890", request=request)

    ollama = OllamaClient(http_client=httpx.Client(transport=httpx.MockTransport(http_err_handler)))
    with pytest.raises(LLMError) as exc_info:
        ollama.generate("hi")
    assert "sk-testsecretkey1234567890" not in str(exc_info.value)


def test_sensitive_file_exclusion_and_safe_file_inclusion(tmp_path: Path) -> None:
    """Excludes .env, keys, and credentials while keeping README, pyproject, and .env.example."""
    sensitive_paths = [
        ".env",
        ".env.local",
        ".env.production",
        "certs/server.pem",
        "certs/private.key",
        "credentials.json",
        "secrets.yaml",
        ".ssh/id_rsa",
        ".aws/credentials",
    ]
    for path in sensitive_paths:
        assert is_sensitive_file(path)[0] is True, f"Expected sensitive: {path}"

    safe_paths = [
        "README.md",
        "pyproject.toml",
        ".env.example",
        "openbag/config.py",
        "src/auth.py",
    ]
    for path in safe_paths:
        assert is_sensitive_file(path)[0] is False, f"Expected safe: {path}"

    # End-to-end: sensitive files never reach loader, embeddings, or ChromaDB
    repo_dir = tmp_path / "sec_repo"
    repo_dir.mkdir()
    repo = Repo.init(repo_dir)
    (repo_dir / ".env").write_text("SECRET_API_KEY=do_not_index_me\n", encoding="utf-8")
    (repo_dir / ".env.example").write_text("OPENBAG_OLLAMA_MODEL=llama3.2\n", encoding="utf-8")
    (repo_dir / "credentials.json").write_text('{"key": "secret"}\n', encoding="utf-8")
    (repo_dir / "README.md").write_text("# Safe Project\n", encoding="utf-8")
    repo.index.add([".env", ".env.example", "credentials.json", "README.md"])

    loaded = load_local_repository_files(repo_dir)
    loaded_paths = {f.path for f in loaded}
    assert loaded_paths == {".env.example", "README.md"}

    class _CountingEmbedder:
        def __init__(self) -> None:
            self.seen_texts: list[str] = []

        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            self.seen_texts.extend(texts)
            return [[0.5, 0.5] for _ in texts]

        def embed_query(self, query: str) -> list[float]:
            return [0.5, 0.5]

    embedder = _CountingEmbedder()
    chroma_dir = tmp_path / "chroma_store"
    store = ChromaVectorStore(persist_dir=chroma_dir)
    pipeline = RAGPipeline(retriever=RepositoryRetriever(embedder=embedder, vector_store=store))
    pipeline.index_repository("sec/repo", chunk_repository(loaded))

    assert all("do_not_index_me" not in txt for txt in embedder.seen_texts)
    if os.name == "posix":
        assert (chroma_dir.stat().st_mode & 0o777) == 0o700


def test_github_url_validation_rejects_malicious_and_local_inputs() -> None:
    """Validates HTTPS/SSH GitHub URLs and rejects embedded creds, bad ports, and local paths."""
    assert parse_github_repo_url("https://github.com/octocat/Hello-World") == "octocat/Hello-World"
    assert parse_github_repo_url("git@github.com:octocat/Hello-World.git") == "octocat/Hello-World"
    assert parse_github_repo_url("octocat/Hello-World") == "octocat/Hello-World"

    malicious_inputs = [
        "https://user:secretpass@github.com/octocat/Hello-World",
        "https://github.com:8443/octocat/Hello-World",
        "ftp://github.com/octocat/Hello-World",
        "file:///etc/passwd",
        "/home/user/repo",
        "./local/repo",
        "../parent/repo",
        "C:\\Users\\dev\\repo",
        "https://github.com/../etc/passwd",
        "git@evil.com:octocat/Hello-World.git",
    ]
    for bad in malicious_inputs:
        with pytest.raises(GitHubServiceError) as exc_info:
            parse_github_repo_url(bad)
        assert "secretpass" not in str(exc_info.value)
