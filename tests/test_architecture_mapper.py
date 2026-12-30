"""Tests for Issue #6 repository architecture mapping, relationships, and Mermaid export."""

from __future__ import annotations

from pathlib import Path

from git import Repo
from typer.testing import CliRunner

from openbag.intelligence import (
    ArchitectureMapper,
    format_markdown_report,
    generate_directory_tree,
)
from openbag.main import app
from openbag.repository import LoadedFile


def _lf(path: str, content: str, language: str = "python") -> LoadedFile:
    return LoadedFile(
        path=path,
        content=content,
        language=language,
        size=len(content),
        line_count=len(content.splitlines()),
    )


def test_directory_tree_ignores_noise_and_respects_depth() -> None:
    """Directory tree excludes ignored dirs and summarizes omitted entries at max_depth."""
    paths = [
        ".git/config",
        ".venv/lib/site.py",
        "node_modules/pkg/index.js",
        "src/app/main.py",
        "src/app/deep/nested/file.py",
        "README.md",
    ]
    tree, omitted = generate_directory_tree(paths, max_depth=2)

    assert ".git" not in tree
    assert ".venv" not in tree
    assert "node_modules" not in tree
    assert "src/" in tree
    assert "README.md" in tree
    assert omitted > 0
    assert "omitted at depth 2" in tree


def test_entry_points_and_important_modules_detection() -> None:
    """Detects Python, Node.js, and Java entry points and important modules."""
    files = [
        _lf(
            "pyproject.toml",
            '[project.scripts]\nopenbag = "openbag.main:app"\n',
            "toml",
        ),
        _lf("pkg/__main__.py", "from .cli import run\nrun()\n", "python"),
        _lf(
            "pkg/cli.py",
            "import os\nif __name__ == '__main__':\n    pass\n",
            "python",
        ),
        _lf("pkg/config.py", "class Settings(BaseSettings):\n    pass\n", "python"),
        _lf(
            "package.json",
            '{"main": "src/index.js", "scripts": {"start": "node src/index.js"}}',
            "json",
        ),
        _lf(
            "src/Main.java",
            "public class Main { public static void main(String[] args) {} }",
            "java",
        ),
    ]
    mapper = ArchitectureMapper()
    report = mapper.build_report("demo/multi", files, depth=3)

    ep_targets = {ep.target for ep in report.entry_points}
    assert "openbag -> openbag.main:app" in ep_targets
    assert "pkg/__main__.py" in ep_targets
    assert "pkg/cli.py" in ep_targets
    assert "src/index.js" in ep_targets
    assert "src/Main.java" in ep_targets

    mod_roles = {m.path: m.role for m in report.important_modules}
    assert mod_roles["pkg/config.py"] == "configuration"
    assert mod_roles["pyproject.toml"] == "build_dependency"


def test_python_internal_and_relative_imports_exclude_external() -> None:
    """Maps internal absolute and relative Python imports while excluding stdlib/external."""
    files = [
        _lf("pkg/__init__.py", "", "python"),
        _lf(
            "pkg/main.py",
            "import os\nimport typer\nfrom .service import run\nfrom pkg import config\n",
            "python",
        ),
        _lf("pkg/service.py", "from . import config\n", "python"),
        _lf("pkg/config.py", "VALUE = 1\n", "python"),
    ]
    mapper = ArchitectureMapper()
    edges, limitations = mapper.extract_module_relationships(files)

    pairs = {(e.source, e.target) for e in edges}
    assert ("pkg/main.py", "pkg/service.py") in pairs
    assert ("pkg/main.py", "pkg/config.py") in pairs
    assert ("pkg/service.py", "pkg/config.py") in pairs
    assert all("os" not in e.target and "typer" not in e.target for e in edges)
    assert limitations == []


def test_mermaid_markdown_empty_malformed_and_unsupported_languages() -> None:
    """Generates valid Mermaid & Markdown and handles empty, malformed, and unsupported files."""
    mapper = ArchitectureMapper()

    empty_report = mapper.build_report("demo/empty", [])
    assert "(empty repository)" in empty_report.directory_tree
    assert empty_report.mermaid_diagram.startswith("flowchart TD")

    files = [
        _lf("bad.py", "def broken(:\n", "python"),
        _lf("main.rs", "fn main() {}\n", "rust"),
    ]
    report = mapper.build_report("demo/mixed", files)
    assert any("Skipped Python import analysis" in lim for lim in report.limitations)
    assert any("rust" in lim for lim in report.limitations)

    md = format_markdown_report(report)
    assert "# Architecture Map: demo/mixed" in md
    assert "```mermaid" in md
    assert "## 8. Limitations & Warnings" in md


def test_cli_architecture_formats_and_output_file(tmp_path: Path) -> None:
    """`openbag architecture` supports terminal, markdown, mermaid, and --output files."""
    repo_dir = tmp_path / "sample_repo"
    repo_dir.mkdir()
    repo = Repo.init(repo_dir)
    (repo_dir / "pkg").mkdir()
    (repo_dir / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "pkg" / "main.py").write_text(
        "from . import helper\nif __name__ == '__main__':\n    pass\n",
        encoding="utf-8",
    )
    (repo_dir / "pkg" / "helper.py").write_text("X = 1\n", encoding="utf-8")
    repo.index.add(["pkg/__init__.py", "pkg/main.py", "pkg/helper.py"])

    runner = CliRunner()
    term_res = runner.invoke(app, ["architecture", str(repo_dir), "--depth", "2"])
    assert term_res.exit_code == 0
    assert "Architecture — sample_repo" in term_res.stdout
    assert "Directory Tree" in term_res.stdout

    md_out = tmp_path / "out" / "arch.md"
    md_res = runner.invoke(
        app,
        ["architecture", str(repo_dir), "--format", "markdown", "--output", str(md_out)],
    )
    assert md_res.exit_code == 0
    assert md_out.is_file()
    assert "# Architecture Map: sample_repo" in md_out.read_text(encoding="utf-8")

    mmd_out = tmp_path / "out" / "arch.mmd"
    mmd_res = runner.invoke(
        app,
        [
            "architecture",
            str(repo_dir),
            "--format",
            "mermaid",
            "--max-nodes",
            "10",
            "--output",
            str(mmd_out),
        ],
    )
    assert mmd_res.exit_code == 0
    mmd_text = mmd_out.read_text(encoding="utf-8")
    assert mmd_text.startswith("flowchart TD")
    assert "pkg/main.py" in mmd_text
