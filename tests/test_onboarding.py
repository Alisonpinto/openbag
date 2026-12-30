"""Tests for Issue #7 new contributor onboarding guide generation and CLI."""

from __future__ import annotations

from pathlib import Path

from git import Repo
from typer.testing import CliRunner

from openbag.github import RepositoryFile, RepositoryMetadata
from openbag.intelligence import OnboardingGenerator, format_onboarding_markdown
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


def test_python_onboarding_guide_and_no_fabricated_files() -> None:
    """Generates accurate Python onboarding guide with documented and suggested commands."""
    files = [
        _lf(
            "README.md",
            "# DemoApp\nA helpful CLI tool.\n\n```bash\npip install -e .\npytest -v\n```\n",
            "markdown",
        ),
        _lf("CONTRIBUTING.md", "# Contributing\nRun tests before opening a PR.\n", "markdown"),
        _lf(
            "pyproject.toml",
            '[project]\nname = "demo"\ndependencies = ["fastapi"]\n'
            '[project.scripts]\ndemo = "demo.main:run"\n',
            "toml",
        ),
        _lf("demo/main.py", "if __name__ == '__main__':\n    pass\n", "python"),
        _lf("tests/test_main.py", "def test_ok():\n    assert True\n", "python"),
    ]
    all_paths = [f.path for f in files]
    guide = OnboardingGenerator().generate("demo/app", files, all_file_paths=all_paths)

    assert "DemoApp" in guide.overview or "helpful CLI tool" in guide.overview
    assert "demo/main.py" in guide.structure_summary or "demo" in guide.structure_summary
    assert all(item.path in all_paths for item in guide.important_files)
    assert all(rec.path in all_paths for rec in guide.reading_order)

    assert any(
        r.command == "pip install -e ." and r.status == "documented" for r in guide.run_instructions
    )
    assert any(
        t.command == "pytest -v" and t.status == "documented" for t in guide.testing_instructions
    )

    md = format_onboarding_markdown(guide)
    assert "# Contributor Onboarding Guide: demo/app" in md
    assert "## 6. Recommended Reading Order" in md
    assert "## 8. Warnings & Analysis Limitations" in md


def test_nodejs_setup_and_test_command_detection() -> None:
    """Detects Node.js scripts and test runner from package.json."""
    files = [
        _lf(
            "package.json",
            '{"main": "src/index.ts", "scripts": {"dev": "vite", "start": "node dist/index.js", '
            '"test": "vitest run"}}',
            "json",
        ),
        _lf("src/index.ts", "console.log('hi');\n", "typescript"),
    ]
    guide = OnboardingGenerator().generate(
        "demo/node",
        files,
        all_file_paths=["package.json", "package-lock.json", "src/index.ts"],
    )

    assert any(
        r.command == "npm run dev" and r.status == "documented" for r in guide.run_instructions
    )
    assert any(
        r.command == "npm run start" and r.status == "documented" for r in guide.run_instructions
    )
    assert any(
        t.framework == "Vitest" and t.command == "npm test" for t in guide.testing_instructions
    )


def test_missing_readme_contributing_tests_and_empty_repo() -> None:
    """Handles missing docs, missing tests, unsupported formats, and empty repos gracefully."""
    gen = OnboardingGenerator()

    empty_guide = gen.generate("demo/empty", [], all_file_paths=[])
    assert any("No README file" in lim for lim in empty_guide.limitations)
    assert any("No CONTRIBUTING guide" in lim for lim in empty_guide.limitations)
    assert any("No test directory" in lim for lim in empty_guide.limitations)
    assert empty_guide.reading_order == []

    rust_guide = gen.generate("demo/rust", [], all_file_paths=["Cargo.toml", "src/main.rs"])
    assert any(
        t.command == "cargo test" and t.status == "suggested"
        for t in rust_guide.testing_instructions
    )
    assert any(f.path == "Cargo.toml" for f in rust_guide.important_files)


def test_cli_onboard_local_and_mocked_github(monkeypatch, tmp_path: Path) -> None:
    """`openbag onboard` supports local repos, markdown export, and mocked GitHub repos."""
    repo_dir = tmp_path / "onboard_repo"
    repo_dir.mkdir()
    repo = Repo.init(repo_dir)
    (repo_dir / "README.md").write_text("# Sample\nA sample project.\n", encoding="utf-8")
    (repo_dir / "requirements.txt").write_text("flask>=3.0\n", encoding="utf-8")
    (repo_dir / "app.py").write_text("if __name__ == '__main__':\n    pass\n", encoding="utf-8")
    repo.index.add(["README.md", "requirements.txt", "app.py"])

    runner = CliRunner()
    term_res = runner.invoke(app, ["onboard", str(repo_dir)])
    assert term_res.exit_code == 0
    assert "Contributor Onboarding" in term_res.stdout
    assert "Recommended Reading Order" in term_res.stdout

    md_file = tmp_path / "ONBOARDING.md"
    md_res = runner.invoke(
        app,
        ["onboard", str(repo_dir), "--format", "markdown", "--output", str(md_file)],
    )
    assert md_res.exit_code == 0
    assert md_file.is_file()
    md_text = md_file.read_text(encoding="utf-8")
    assert "# Contributor Onboarding Guide: onboard_repo" in md_text
    assert "README.md" in md_text

    # Mocked GitHub repository support
    monkeypatch.setattr(
        "openbag.cli.commands.fetch_github_repository",
        lambda target: RepositoryMetadata(
            full_name="octocat/Hello-World",
            default_branch="main",
            github_slug="octocat/Hello-World",
        ),
    )
    monkeypatch.setattr(
        "openbag.cli.commands.list_github_repository_files",
        lambda target, ref=None: [RepositoryFile(path="README.md", size=20)],
    )
    monkeypatch.setattr(
        "openbag.cli.commands.load_github_repository_files",
        lambda target, ref=None: [_lf("README.md", "# Hello-World\nDemo repo.\n", "markdown")],
    )

    gh_res = runner.invoke(app, ["onboard", "https://github.com/octocat/Hello-World"])
    assert gh_res.exit_code == 0
    assert "octocat/Hello-World" in gh_res.stdout
