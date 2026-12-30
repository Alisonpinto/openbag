"""Shared fixtures for OpenBag integration tests."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from git import Repo


class DeterministicEmbedder:
    """Offline deterministic embedder for integration tests (no model downloads)."""

    _KEYWORDS = (
        "auth",
        "token",
        "verify",
        "config",
        "settings",
        "cli",
        "typer",
        "database",
        "test",
        "utils",
        "server",
    )

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        lowered = query.lower()
        vec = [float(lowered.count(kw)) for kw in self._KEYWORDS]
        digest = hashlib.sha256(lowered.encode("utf-8")).digest()
        vec.append((digest[0] / 255.0) * 0.01)
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]


@pytest.fixture
def isolated_openbag_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Isolate OpenBag config, ChromaDB, and HF cache to a temporary directory."""
    cfg_file = tmp_path / "config" / "config.env"
    chroma_dir = tmp_path / "chroma"
    hf_dir = tmp_path / "hf_cache"
    monkeypatch.setenv("OPENBAG_CONFIG_FILE", str(cfg_file))
    monkeypatch.setenv("OPENBAG_VECTOR_DB_DIR", str(chroma_dir))
    monkeypatch.setenv("HF_HOME", str(hf_dir))
    return tmp_path


@pytest.fixture
def py_git_repo(tmp_path: Path) -> Path:
    """Create a temporary Python Git repository with source, tests, config, and binaries."""
    repo_dir = tmp_path / "py_repo"
    repo_dir.mkdir()
    repo = Repo.init(repo_dir)

    (repo_dir / "README.md").write_text(
        "# PySample\nA sample Python application.\n\n```bash\npip install -e .\npytest -v\n```\n",
        encoding="utf-8",
    )
    (repo_dir / "pyproject.toml").write_text(
        '[project]\nname = "pysample"\ndependencies = ["fastapi", "pydantic"]\n'
        '[project.scripts]\npysample = "src.main:run"\n',
        encoding="utf-8",
    )
    (repo_dir / "src").mkdir()
    (repo_dir / "src" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "src" / "config.py").write_text(
        "class AppConfig:\n    debug: bool = False\n    timeout: int = 30\n",
        encoding="utf-8",
    )
    (repo_dir / "src" / "auth.py").write_text(
        "from .config import AppConfig\n\n"
        "def verify_token(token: str) -> bool:\n"
        "    return bool(token and token.startswith('ok_'))\n",
        encoding="utf-8",
    )
    (repo_dir / "src" / "main.py").write_text(
        "from .auth import verify_token\n\n"
        "def run() -> bool:\n"
        "    return verify_token('ok_1')\n\n"
        "if __name__ == '__main__':\n"
        "    run()\n",
        encoding="utf-8",
    )
    (repo_dir / "tests").mkdir()
    (repo_dir / "tests" / "test_auth.py").write_text(
        "from src.auth import verify_token\n\n"
        "def test_verify():\n"
        "    assert verify_token('ok_1')\n",
        encoding="utf-8",
    )
    (repo_dir / "assets").mkdir()
    (repo_dir / "assets" / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")
    (repo_dir / ".venv").mkdir()
    (repo_dir / ".venv" / "ignored.py").write_text("x = 1\n", encoding="utf-8")

    repo.index.add(
        [
            "README.md",
            "pyproject.toml",
            "src/__init__.py",
            "src/config.py",
            "src/auth.py",
            "src/main.py",
            "tests/test_auth.py",
            "assets/logo.png",
            ".venv/ignored.py",
        ]
    )
    return repo_dir


@pytest.fixture
def js_git_repo(tmp_path: Path) -> Path:
    """Create a temporary Node.js Git repository."""
    repo_dir = tmp_path / "js_repo"
    repo_dir.mkdir()
    repo = Repo.init(repo_dir)

    (repo_dir / "package.json").write_text(
        '{"name": "js-sample", "main": "src/index.js", '
        '"scripts": {"start": "node src/index.js", "test": "vitest run"}, '
        '"dependencies": {"react": "^18.0.0"}}',
        encoding="utf-8",
    )
    (repo_dir / "package-lock.json").write_text('{"lockfileVersion": 3}', encoding="utf-8")
    (repo_dir / "src").mkdir()
    (repo_dir / "src" / "utils.js").write_text("export function add(a, b) { return a + b; }\n")
    (repo_dir / "src" / "index.js").write_text(
        "import { add } from './utils';\nconsole.log(add(1, 2));\n"
    )
    repo.index.add(["package.json", "package-lock.json", "src/utils.js", "src/index.js"])
    return repo_dir


@pytest.fixture
def empty_git_repo(tmp_path: Path) -> Path:
    """Create an empty temporary Git repository."""
    repo_dir = tmp_path / "empty_repo"
    repo_dir.mkdir()
    Repo.init(repo_dir)
    return repo_dir
