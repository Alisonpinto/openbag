"""Tests for the OpenBag Typer CLI."""

from __future__ import annotations

from pathlib import Path

from git import Repo
from typer.testing import CliRunner

from openbag import __version__
from openbag.github import GitHubIssue, RepositoryFile, RepositoryMetadata
from openbag.intelligence import FileReference, RepositoryAnswer
from openbag.llm import LLMError
from openbag.main import app
from openbag.rag import IndexResult
from openbag.repository import LoadedFile
from openbag.vectorstore import StoredMatch

runner = CliRunner()


def test_help_and_version(tmp_path: Path) -> None:
    """Root help (-h/--help), version (-v/--version), setup, and analyze flags exit cleanly."""
    import subprocess
    import sys

    help_result = runner.invoke(app, ["--help"])
    assert help_result.exit_code == 0
    assert "analyze" in help_result.stdout
    assert "setup" in help_result.stdout
    assert "explain-issue" in help_result.stdout

    short_help = runner.invoke(app, ["-h"])
    assert short_help.exit_code == 0
    assert "analyze" in short_help.stdout

    # Both primary 'analyze' and hidden alias 'analyse' invoke the same command
    analyze_help = runner.invoke(app, ["analyze", "--help"])
    analyse_help = runner.invoke(app, ["analyse", "--help"])
    assert analyze_help.exit_code == 0
    assert analyse_help.exit_code == 0
    assert analyze_help.stdout.replace("analyze", "analyse") == analyse_help.stdout

    setup_help = runner.invoke(app, ["setup", "--help"])
    assert setup_help.exit_code == 0
    assert "--check" in setup_help.stdout
    assert "--advanced" in setup_help.stdout

    version_flag = runner.invoke(app, ["--version"])
    assert version_flag.exit_code == 0
    assert __version__ in version_flag.stdout

    short_version = runner.invoke(app, ["-v"])
    assert short_version.exit_code == 0
    assert __version__ in short_version.stdout

    version_cmd = runner.invoke(app, ["version"])
    assert version_cmd.exit_code == 0
    assert __version__ in version_cmd.stdout

    # Subprocess invocation from outside the repo root works cleanly
    proc = subprocess.run(
        [sys.executable, "-m", "openbag", "-v"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert __version__ in proc.stdout


def test_config_command_masks_token(monkeypatch, tmp_path: Path) -> None:
    """Config command renders settings table and masks GitHub token."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENBAG_GITHUB_TOKEN", "ghp_secret_value")

    result = runner.invoke(app, ["config"])

    assert result.exit_code == 0
    assert "OpenBag Configuration" in result.stdout
    assert "*** (configured)" in result.stdout
    assert "ghp_secret_value" not in result.stdout


def test_analyse_local_git_and_github_targets(monkeypatch, tmp_path: Path) -> None:
    """Analyse inspects local Git repos and mocked GitHub URLs, rejecting invalid targets."""
    # Non-git directory should fail cleanly
    non_git = tmp_path / "plain_dir"
    non_git.mkdir()
    non_git_result = runner.invoke(app, ["analyse", str(non_git)])
    assert non_git_result.exit_code == 1
    assert "Repository Error" in non_git_result.stdout

    # Valid local Git repo (use --no-index to avoid model download in unit tests)
    git_dir = tmp_path / "local_repo"
    git_dir.mkdir()
    repo = Repo.init(git_dir)
    (git_dir / "main.py").write_text("x = 1\n", encoding="utf-8")
    repo.index.add(["main.py"])

    local_result = runner.invoke(app, ["analyse", str(git_dir), "--no-index"])
    assert local_result.exit_code == 0
    assert "Local Git" in local_result.stdout
    assert "main.py" in local_result.stdout

    # Mocked GitHub URL with mocked RAGPipeline indexing
    monkeypatch.setattr(
        "openbag.cli.commands.RAGPipeline.index_repository",
        lambda self, repo_name, chunks, reset=True: IndexResult(
            repo_name=repo_name,
            collection_name="openbag_octocat_Hello-World",
            chunks_indexed=len(chunks),
        ),
    )
    monkeypatch.setattr(
        "openbag.cli.commands.fetch_github_repository",
        lambda target: RepositoryMetadata(
            full_name="octocat/Hello-World",
            description="Test repo",
            default_branch="main",
            language="Python",
            stars=10,
            open_issues_count=2,
            url="https://github.com/octocat/Hello-World",
            github_slug="octocat/Hello-World",
        ),
    )
    monkeypatch.setattr(
        "openbag.cli.commands.list_github_repository_files",
        lambda target, ref=None: [RepositoryFile(path="README.md", size=100)],
    )
    monkeypatch.setattr(
        "openbag.cli.commands.load_github_repository_files",
        lambda target, ref=None: [
            LoadedFile(
                path="README.md",
                content="# Hello\nWorld\n",
                language="markdown",
                size=14,
                line_count=2,
            )
        ],
    )

    gh_result = runner.invoke(app, ["analyse", "https://github.com/octocat/Hello-World"])
    assert gh_result.exit_code == 0
    assert "octocat/Hello-World" in gh_result.stdout
    assert "README.md" in gh_result.stdout
    assert "Chunks Generated" in gh_result.stdout

    bad_result = runner.invoke(app, ["analyse", str(tmp_path / "does-not-exist")])
    assert bad_result.exit_code == 1
    assert "Repository Error" in bad_result.stdout


def test_issues_and_explain_issue_commands(monkeypatch) -> None:
    """Issues and explain-issue render mocked GitHub issues."""
    sample_issue = GitHubIssue(
        number=42,
        title="Add unit tests",
        body="Please add tests for config loading.",
        labels=["good first issue"],
        url="https://github.com/octocat/Hello-World/issues/42",
        author="alice",
        comments_count=2,
    )
    monkeypatch.setattr(
        "openbag.cli.commands.fetch_open_issues",
        lambda slug, limit=10: [sample_issue],
    )
    monkeypatch.setattr(
        "openbag.cli.commands.fetch_issue_detail",
        lambda slug, number: sample_issue,
    )

    monkeypatch.setattr(
        "openbag.cli.commands.RAGPipeline.retrieve_context",
        lambda self, repo_name, query, top_k=5: [],
    )
    monkeypatch.setattr(
        "openbag.cli.commands.OllamaClient.generate",
        lambda self, prompt, system_prompt=None: (
            '{"difficulty": "beginner", "estimated_complexity": "Low", '
            '"required_skills": ["Python", "Unit testing"], '
            '"relevant_files": ["openbag/config.py"], '
            '"rationale": "Isolated config test addition.", '
            '"suggested_starting_point": "Add tests in tests/test_config.py."}'
        ),
    )

    issues_result = runner.invoke(
        app,
        ["issues", "--repo", "https://github.com/octocat/Hello-World", "--level", "beginner"],
    )
    assert issues_result.exit_code == 0
    assert "Classified Issues" in issues_result.stdout
    assert "Add unit" in issues_result.stdout
    assert "Beginner" in issues_result.stdout

    explain_result = runner.invoke(
        app,
        ["explain-issue", "42", "--repo", "https://github.com/octocat/Hello-World"],
    )
    assert explain_result.exit_code == 0
    assert "Add unit tests" in explain_result.stdout
    assert "Suggested Implementation Plan" in explain_result.stdout
    assert "Suggested Tests" in explain_result.stdout


def test_ask_command_with_mocked_rag_and_llm(monkeypatch) -> None:
    """Ask command renders LLM answer and retrieved context table."""
    sample_match = StoredMatch(
        chunk_id="app.py:1-5:0",
        content="def main(): pass",
        file_path="app.py",
        language="python",
        start_line=1,
        end_line=5,
        symbol_name="main",
        symbol_kind="function",
        distance=0.123,
    )
    monkeypatch.setattr(
        "openbag.cli.commands.RAGPipeline.retrieve_context",
        lambda self, repo_name, query, top_k=5: [sample_match],
    )
    refs = [
        FileReference(
            file_path="app.py",
            start_line=1,
            end_line=5,
            symbol_name="main",
            symbol_kind="function",
        )
    ]
    monkeypatch.setattr(
        "openbag.cli.commands.RepositoryAnalyzer.stream_ask_repository",
        lambda self, repo_name, query, top_k=5: (
            refs,
            iter(["The entrypoint is ", "`main()` in `app.py:1-5`."]),
        ),
    )
    monkeypatch.setattr(
        "openbag.cli.commands.RepositoryAnalyzer.ask_repository",
        lambda self, repo_name, query, top_k=5: RepositoryAnswer(
            question=query,
            repo_name=repo_name,
            answer="The entrypoint is `main()` in `app.py:1-5`.",
            references=refs,
        ),
    )

    result = runner.invoke(
        app,
        ["ask", "Where is main?", "--repo", "https://github.com/octocat/Hello-World"],
    )
    assert result.exit_code == 0
    assert "OpenBag Answer" in result.stdout
    assert "File References" in result.stdout
    assert "app.py:1-5" in result.stdout

    no_stream_result = runner.invoke(
        app,
        [
            "ask",
            "Where is main?",
            "--repo",
            "https://github.com/octocat/Hello-World",
            "--no-stream",
        ],
    )
    assert no_stream_result.exit_code == 0
    assert "OpenBag Answer" in no_stream_result.stdout

    def failing_stream(*args, **kwargs):
        def _err_gen():
            raise LLMError("Cannot connect to Ollama")
            yield ""

        return refs, _err_gen()

    monkeypatch.setattr(
        "openbag.cli.commands.RepositoryAnalyzer.stream_ask_repository",
        failing_stream,
    )
    fallback_result = runner.invoke(
        app,
        ["ask", "Where is main?", "--repo", "https://github.com/octocat/Hello-World"],
    )
    assert fallback_result.exit_code == 0
    assert "LLM Inference Error" in fallback_result.stdout
    assert "Retrieved Context" in fallback_result.stdout


def test_architecture_and_explain_symbol_commands(monkeypatch, tmp_path: Path) -> None:
    """Architecture and explain-symbol CLI commands render expected output."""
    git_dir = tmp_path / "arch_repo"
    git_dir.mkdir()
    repo = Repo.init(git_dir)
    (git_dir / "app.py").write_text("def run():\n    return 1\n", encoding="utf-8")
    repo.index.add(["app.py"])

    monkeypatch.setattr(
        "openbag.cli.commands.RAGPipeline.retrieve_context",
        lambda self, repo_name, query, top_k=8: [
            StoredMatch(
                chunk_id="app.py:1-2:0",
                content="def run():\n    return 1",
                file_path="app.py",
                language="python",
                start_line=1,
                end_line=2,
                symbol_name="run",
                symbol_kind="function",
            )
        ],
    )
    monkeypatch.setattr(
        "openbag.cli.commands.OllamaClient.generate",
        lambda self, prompt, system_prompt=None: "Single-module app centered on `app.py`.",
    )

    arch_result = runner.invoke(app, ["architecture", str(git_dir), "--no-index"])
    assert arch_result.exit_code == 0
    assert "Architecture" in arch_result.stdout
    assert "Directory Tree" in arch_result.stdout

    sym_result = runner.invoke(app, ["explain-symbol", "run", "--repo", str(git_dir)])
    assert sym_result.exit_code == 0
    assert "Symbol: run" in sym_result.stdout
    assert "app.py:1-2" in sym_result.stdout


def test_recommend_command(monkeypatch) -> None:
    """Recommend command ranks issues for the provided skill profile."""
    sample_issue = GitHubIssue(
        number=42,
        title="Add Python unit tests",
        body="Add unit tests for config.",
        labels=["good first issue"],
        url="https://github.com/octocat/Hello-World/issues/42",
        author="alice",
        comments_count=1,
    )
    monkeypatch.setattr(
        "openbag.cli.commands.fetch_open_issues",
        lambda slug, limit=10: [sample_issue],
    )
    monkeypatch.setattr(
        "openbag.cli.commands.RAGPipeline.retrieve_context",
        lambda self, repo_name, query, top_k=5: [],
    )
    monkeypatch.setattr(
        "openbag.cli.commands.OllamaClient.generate",
        lambda self, prompt, system_prompt=None: (
            '{"difficulty": "beginner", "estimated_complexity": "Low", '
            '"required_skills": ["Python", "Unit testing"], '
            '"relevant_files": ["openbag/config.py"], '
            '"rationale": "Isolated test addition.", '
            '"suggested_starting_point": "Add tests in tests/test_config.py."}'
        ),
    )

    result = runner.invoke(
        app,
        [
            "recommend",
            "--repo",
            "https://github.com/octocat/Hello-World",
            "--language",
            "Python",
            "--experience",
            "beginner",
        ],
    )
    assert result.exit_code == 0
    assert "Issue #42" in result.stdout
    assert "Match Score:" in result.stdout
    assert "Python" in result.stdout


def test_roadmap_stub_commands() -> None:
    """Invalid argument rejections behave as expected."""
    assert runner.invoke(app, ["issues", "--level", "expert"]).exit_code != 0
    assert runner.invoke(app, ["explain-issue", "0"]).exit_code != 0
