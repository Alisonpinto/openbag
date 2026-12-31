"""Tests for Issue #12 interactive setup wizard, diagnostics, and config persistence."""

from __future__ import annotations

import os
from io import StringIO
from pathlib import Path

from rich.console import Console
from typer.testing import CliRunner

from openbag.cli.interactive import render_welcome
from openbag.cli.setup import CheckStatus, inspect_environment, run_setup_wizard
from openbag.config import OpenBagSettings, save_user_config
from openbag.llm import LLMError
from openbag.main import app


def test_environment_inspection_all_available_and_missing_cases(
    monkeypatch, tmp_path: Path
) -> None:
    """Detects available tools, missing Git, optional packages, and Ollama/embedding state."""
    cfg_path = tmp_path / "openbag" / "config.env"
    cfg_path.parent.mkdir(parents=True)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))

    # Case 1: All available
    monkeypatch.setattr("openbag.cli.setup.shutil.which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr("openbag.cli.setup._is_package_importable", lambda mod: True)
    monkeypatch.setattr(
        "openbag.cli.setup.OllamaClient.list_models",
        lambda self: ["llama3.2:latest"],
    )
    emb_dir = tmp_path / "hf" / "hub" / "models--BAAI--bge-small-en-v1.5"
    emb_dir.mkdir(parents=True)

    settings = OpenBagSettings(_env_file=None, github_token="ghp_test123")
    ok_report = inspect_environment(settings=settings, config_path=cfg_path)
    assert ok_report.git_check.status == CheckStatus.OK
    assert ok_report.ollama_service_check.status == CheckStatus.OK
    assert ok_report.ollama_model_check.status == CheckStatus.OK
    assert ok_report.embedding_model_check.status == CheckStatus.OK
    assert ok_report.github_auth_check.status == CheckStatus.OK
    assert "ghp_test123" not in ok_report.github_auth_check.detail

    # Case 2: Missing Git, missing optional chromadb, Ollama available but model missing
    monkeypatch.setattr(
        "openbag.cli.setup.shutil.which",
        lambda name: None if name == "git" else f"/usr/bin/{name}",
    )
    monkeypatch.setattr(
        "openbag.cli.setup._is_package_importable",
        lambda mod: mod != "chromadb",
    )
    monkeypatch.setattr(
        "openbag.cli.setup.OllamaClient.list_models",
        lambda self: ["mistral:latest"],
    )
    warn_report = inspect_environment(
        settings=OpenBagSettings(_env_file=None, embedding_model="BAAI/missing-emb"),
        config_path=cfg_path,
    )
    assert warn_report.git_check.status == CheckStatus.MISSING
    assert any(
        p.name == "chromadb" and p.status == CheckStatus.MISSING
        for p in warn_report.optional_packages
    )
    assert warn_report.ollama_model_check.status == CheckStatus.WARN
    assert "ollama pull" in warn_report.ollama_model_check.install_hint
    assert warn_report.embedding_model_check.status == CheckStatus.WARN

    # Case 3: Ollama offline
    def offline_models(self):
        raise LLMError("Cannot connect to Ollama")

    monkeypatch.setattr("openbag.cli.setup.OllamaClient.list_models", offline_models)
    off_report = inspect_environment(settings=OpenBagSettings(_env_file=None), config_path=cfg_path)
    assert off_report.ollama_service_check.status == CheckStatus.WARN
    assert "ollama serve" in off_report.ollama_service_check.install_hint


def test_guided_wizard_saves_preserves_existing_and_masks_token(
    monkeypatch, tmp_path: Path
) -> None:
    """Wizard saves updated preferences, validates GitHub token, and never prints secrets."""
    cfg_path = tmp_path / "config.env"
    save_user_config({"OPENBAG_RETRIEVAL_TOP_K": "9"}, config_path=cfg_path)
    monkeypatch.setenv("OPENBAG_CONFIG_FILE", str(cfg_path))
    monkeypatch.setattr("openbag.cli.setup.OllamaClient.list_models", lambda self: ["llama3.2"])

    answers = iter(
        [
            "python, rust",  # languages
            "intermediate",  # experience
            "git, docker",  # knowledge
            "skip",  # ollama_model
            "skip",  # ollama_base_url
            "skip",  # embedding_model
            "yes",  # github action
            "y",  # confirm save
        ]
    )
    secret_calls: list[str] = []

    def fake_secret(label: str) -> str:
        secret_calls.append(label)
        return "ghp_super_secret_token_value"

    def fake_validator(tok: str) -> tuple[bool, str]:
        if tok == "ghp_super_secret_token_value":
            return True, "Authenticated as @octocat"
        return False, "Invalid token"

    buf = StringIO()
    test_console = Console(file=buf, width=100, force_terminal=False)
    ok = run_setup_wizard(
        console=test_console,
        config_path=cfg_path,
        prompt_fn=lambda label, default: next(answers),
        secret_prompt_fn=fake_secret,
        token_validator=fake_validator,
    )

    assert ok is True
    out = buf.getvalue()
    assert "OpenBag Setup Complete" in out
    assert "ghp_super_secret_token_value" not in out
    assert "*** (configured)" in out

    saved_text = cfg_path.read_text(encoding="utf-8")
    assert "OPENBAG_RETRIEVAL_TOP_K=9" in saved_text
    assert 'OPENBAG_DEV_LANGUAGES=["python", "rust"]' in saved_text
    assert "OPENBAG_DEV_EXPERIENCE=intermediate" in saved_text
    assert "OPENBAG_GITHUB_TOKEN=ghp_super_secret_token_value" in saved_text
    if os.name == "posix":
        assert (cfg_path.stat().st_mode & 0o777) == 0o600


def test_wizard_github_failure_skip_cancel_and_write_error(monkeypatch, tmp_path: Path) -> None:
    """Handles invalid GitHub tokens, cancellation, and write errors without corruption."""
    cfg_path = tmp_path / "config.env"
    save_user_config({"OPENBAG_OLLAMA_MODEL": "custom-model"}, config_path=cfg_path)
    monkeypatch.setenv("OPENBAG_CONFIG_FILE", str(cfg_path))
    monkeypatch.setattr("openbag.cli.setup.OllamaClient.list_models", lambda self: [])

    # Cancel midway does not overwrite existing config
    cancel_answers = iter(["python", "cancel"])
    buf = StringIO()
    cancelled = run_setup_wizard(
        console=Console(file=buf, width=90, force_terminal=False),
        config_path=cfg_path,
        prompt_fn=lambda label, default: next(cancel_answers),
    )
    assert cancelled is False
    assert "Setup cancelled" in buf.getvalue()
    assert "OPENBAG_OLLAMA_MODEL=custom-model" in cfg_path.read_text(encoding="utf-8")

    # Invalid token retries then skips
    retry_answers = iter(["skip", "skip", "skip", "skip", "skip", "skip", "yes", "skip", "y"])
    buf2 = StringIO()
    ok_skip = run_setup_wizard(
        console=Console(file=buf2, width=90, force_terminal=False),
        config_path=cfg_path,
        prompt_fn=lambda label, default: next(retry_answers),
        secret_prompt_fn=lambda _: "bad_tok",
        token_validator=lambda _: (False, "Invalid GitHub token"),
    )
    assert ok_skip is True
    assert "Invalid GitHub token" in buf2.getvalue()

    # Save OSError preserves original config
    def fail_save(updates, config_path=None):
        raise OSError("Disk full")

    monkeypatch.setattr("openbag.cli.setup.save_user_config", fail_save)
    err_answers = iter(["python", "skip", "skip", "skip", "skip", "skip", "skip", "y"])
    buf3 = StringIO()
    failed = run_setup_wizard(
        console=Console(file=buf3, width=90, force_terminal=False),
        config_path=cfg_path,
        prompt_fn=lambda label, default: next(err_answers),
    )
    assert failed is False
    assert "Save Error" in buf3.getvalue()
    assert "OPENBAG_OLLAMA_MODEL=custom-model" in cfg_path.read_text(encoding="utf-8")


def test_cli_setup_check_non_interactive_and_welcome_status(monkeypatch, tmp_path: Path) -> None:
    """`openbag setup --check` / `--non-interactive` and welcome screen /setup tip work."""
    cfg_path = tmp_path / "missing" / "config.env"
    monkeypatch.setenv("OPENBAG_CONFIG_FILE", str(cfg_path))
    monkeypatch.setattr("openbag.cli.setup.OllamaClient.list_models", lambda self: [])

    # Welcome screen recommends /setup when config file does not exist
    buf = StringIO()
    render_welcome(
        Console(file=buf, width=100, force_terminal=False),
        cwd=tmp_path,
        ollama_available=False,
    )
    assert "/setup" in buf.getvalue()

    runner = CliRunner()
    check_res = runner.invoke(app, ["setup", "--check"])
    assert check_res.exit_code == 0
    assert "OpenBag Environment Check" in check_res.stdout

    non_int = runner.invoke(app, ["setup", "--non-interactive"])
    assert non_int.exit_code == 0
    assert "Non-interactive check complete" in non_int.stdout


def test_setup_languages_prompt_default_and_enter(monkeypatch, tmp_path: Path) -> None:
    """Pressing Enter on the languages prompt accepts a real default and never echoes the label."""
    cfg_path = tmp_path / "config.env"
    monkeypatch.setenv("OPENBAG_CONFIG_FILE", str(cfg_path))
    monkeypatch.delenv("OPENBAG_DEV_LANGUAGES", raising=False)
    monkeypatch.setattr("openbag.cli.setup.OllamaClient.list_models", lambda self: [])

    runner = CliRunner()
    # Press Enter through all 7 prompts (languages, experience, knowledge, model, url, emb, github)
    # then confirm save with 'y'.
    result = runner.invoke(app, ["setup"], input="\n\n\n\n\n\n\ny\n")
    assert result.exit_code == 0
    assert "[Preferred programming languages]" not in result.stdout
    assert "[Python, JavaScript]" in result.stdout

    saved_text = cfg_path.read_text(encoding="utf-8")
    assert 'OPENBAG_DEV_LANGUAGES=["Python", "JavaScript"]' in saved_text
