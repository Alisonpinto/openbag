"""Tests for repository loading, filtering, Tree-sitter parsing, and chunking."""

from __future__ import annotations

from pathlib import Path

from git import Repo

from openbag.repository import (
    LoadedFile,
    chunk_parsed_file,
    chunk_repository,
    detect_language,
    load_local_repository_files,
    parse_file,
    should_ignore_file,
)


def test_detect_language_and_ignore_rules() -> None:
    """Detects common languages and filters ignored directories/extensions."""
    assert detect_language("src/app.py") == "python"
    assert detect_language("README.md") == "markdown"
    assert detect_language("web/index.tsx") == "typescript"
    assert detect_language("Dockerfile") == "dockerfile"
    assert detect_language("data.xyz") == "unknown"

    assert should_ignore_file(".git/config") is True
    assert should_ignore_file("node_modules/pkg/index.js") is True
    assert should_ignore_file("assets/logo.png") is True
    assert should_ignore_file("static/bundle.min.js") is True
    assert should_ignore_file("big.py", size=600 * 1024, max_file_size_kb=512) is True
    assert should_ignore_file("openbag/main.py", size=1024, max_file_size_kb=512) is False


def test_load_local_repository_files_filters_binaries(tmp_path: Path) -> None:
    """Loads valid source files while skipping binary and ignored files."""
    repo = Repo.init(tmp_path)
    (tmp_path / "app.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")
    (tmp_path / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")
    (tmp_path / "raw.dat").write_bytes(b"abc\x00def")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "lib.js").write_text("console.log(1);", encoding="utf-8")

    repo.index.add(["app.py", "logo.png", "raw.dat", "node_modules/lib.js"])

    loaded = load_local_repository_files(tmp_path)
    assert [f.path for f in loaded] == ["app.py"]
    assert loaded[0].language == "python"
    assert loaded[0].line_count == 2


def test_parse_python_and_markdown_files() -> None:
    """Tree-sitter extracts Python symbols and Markdown parser extracts headings."""
    py_code = (
        "@decorator\n"
        "def hello(name: str) -> str:\n"
        "    return f'Hello {name}'\n\n"
        "class Greeter:\n"
        "    def greet(self) -> None:\n"
        "        pass\n"
    )
    py_file = LoadedFile(
        path="greeter.py",
        content=py_code,
        language="python",
        size=len(py_code),
        line_count=len(py_code.splitlines()),
    )
    parsed_py = parse_file(py_file)
    assert [(s.name, s.kind) for s in parsed_py.symbols] == [
        ("hello", "function"),
        ("Greeter", "class"),
    ]
    assert parsed_py.symbols[0].start_line == 1
    assert "@decorator" in parsed_py.symbols[0].content

    md_text = "# Intro\nWelcome.\n\n## Setup\nRun pip.\n"
    md_file = LoadedFile(
        path="README.md",
        content=md_text,
        language="markdown",
        size=len(md_text),
        line_count=len(md_text.splitlines()),
    )
    parsed_md = parse_file(md_file)
    assert [s.name for s in parsed_md.symbols] == ["Intro", "Setup"]


def test_chunking_preserves_metadata_and_splits_large_blocks() -> None:
    """Chunks preserve file metadata and split oversized blocks with line bounds."""
    long_body = "\n".join(f"line_{i} = {i}" for i in range(60))
    txt_file = LoadedFile(
        path="config.txt",
        content=long_body,
        language="text",
        size=len(long_body),
        line_count=60,
    )
    parsed = parse_file(txt_file)
    chunks = chunk_parsed_file(parsed, max_chunk_chars=180, overlap_lines=2)

    assert len(chunks) > 1
    assert all(c.file_path == "config.txt" for c in chunks)
    assert chunks[0].start_line == 1
    assert chunks[-1].end_line == 60

    py_file = LoadedFile(
        path="mod.py",
        content="def add(a, b):\n    return a + b\n",
        language="python",
        size=31,
        line_count=2,
    )
    repo_chunks = chunk_repository([py_file])
    assert len(repo_chunks) == 1
    assert repo_chunks[0].symbol_name == "add"
    assert repo_chunks[0].symbol_kind == "function"
