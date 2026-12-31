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
        advanced=True,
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
        advanced=True,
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
        advanced=True,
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


def test_setup_ollama_auto_detects_coding_model_and_selects_default(
    monkeypatch, tmp_path: Path
) -> None:
    """Queries /api/tags, lists detected models, and auto-defaults to a coding model."""
    import httpx

    cfg_path = tmp_path / "config.env"
    monkeypatch.setenv("OPENBAG_CONFIG_FILE", str(cfg_path))
    monkeypatch.delenv("OPENBAG_OLLAMA_MODEL", raising=False)
    monkeypatch.setattr(
        "openbag.cli.setup.OllamaClient.list_models",
        lambda self: ["llama3.2:latest", "qwen2.5-coder:3b", "mistral:latest"],
    )

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "models": [
                    {"name": "llama3.2:latest"},
                    {"name": "qwen2.5-coder:3b"},
                    {"name": "mistral:latest"},
                ]
            }

    requested_urls: list[str] = []

    def fake_get(url: str, timeout: float = 2.0) -> FakeResponse:
        requested_urls.append(url)
        return FakeResponse()

    monkeypatch.setattr(httpx, "get", fake_get)

    runner = CliRunner()
    # Accept defaults for all prompts (Enter on model selection picks default index 2)
    result = runner.invoke(app, ["setup"], input="\n\n\n\n\n\n\ny\n")
    assert result.exit_code == 0
    assert any(u.endswith("/api/tags") for u in requested_urls)
    assert "1. llama3.2:latest" in result.stdout
    assert "2. qwen2.5-coder:3b (recommended)" in result.stdout
    assert "3. mistral:latest" in result.stdout

    saved_text = cfg_path.read_text(encoding="utf-8")
    assert "OPENBAG_OLLAMA_MODEL=qwen2.5-coder:3b" in saved_text


def test_setup_ollama_offline_and_empty_models_fallback_to_manual(
    monkeypatch, tmp_path: Path
) -> None:
    """Falls back cleanly to manual model prompt when Ollama is offline or has no models."""
    import httpx

    cfg_path = tmp_path / "config.env"
    monkeypatch.setenv("OPENBAG_CONFIG_FILE", str(cfg_path))
    monkeypatch.delenv("OPENBAG_OLLAMA_MODEL", raising=False)
    monkeypatch.setattr("openbag.cli.setup.OllamaClient.list_models", lambda self: [])

    # Case 1: Connection error
    def fail_get(url: str, timeout: float = 2.0):
        raise httpx.ConnectError("Connection refused")

    monkeypatch.setattr(httpx, "get", fail_get)
    buf1 = StringIO()
    answers1 = iter(["skip", "codellama:7b", "y"])
    ok1 = run_setup_wizard(
        console=Console(file=buf1, width=100, force_terminal=False),
        config_path=cfg_path,
        prompt_fn=lambda label, default: next(answers1),
    )
    assert ok1 is True
    assert "No local Ollama models detected" in buf1.getvalue()
    assert "OPENBAG_OLLAMA_MODEL=codellama:7b" in cfg_path.read_text(encoding="utf-8")

    # Case 2: Empty models list from /api/tags
    class EmptyResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"models": []}

    monkeypatch.setattr(httpx, "get", lambda url, timeout=2.0: EmptyResponse())
    buf2 = StringIO()
    answers2 = iter(["skip", "mistral:latest", "y"])
    ok2 = run_setup_wizard(
        console=Console(file=buf2, width=100, force_terminal=False),
        config_path=cfg_path,
        prompt_fn=lambda label, default: next(answers2),
    )
    assert ok2 is True
    assert "No local Ollama models detected" in buf2.getvalue()
    assert "OPENBAG_OLLAMA_MODEL=mistral:latest" in cfg_path.read_text(encoding="utf-8")


def test_setup_quick_mode_two_prompts_and_advanced_flag(monkeypatch, tmp_path: Path) -> None:
    """Quick setup asks only 2 prompts; --advanced shows the full set of prompts."""
    import httpx

    cfg_path = tmp_path / "config.env"
    monkeypatch.setenv("OPENBAG_CONFIG_FILE", str(cfg_path))
    monkeypatch.delenv("OPENBAG_DEV_LANGUAGES", raising=False)
    monkeypatch.delenv("OPENBAG_OLLAMA_MODEL", raising=False)
    monkeypatch.setattr("openbag.cli.setup.OllamaClient.list_models", lambda self: [])
    monkeypatch.setattr(
        httpx,
        "get",
        lambda url, timeout=2.0: (_ for _ in ()).throw(httpx.ConnectError("offline")),
    )

    seen_prompts: list[str] = []
    quick_answers = iter(["Python, Go", "llama3.2", "y"])

    def record_prompt(label: str, default: str) -> str:
        seen_prompts.append(label)
        return next(quick_answers)

    buf = StringIO()
    ok = run_setup_wizard(
        console=Console(file=buf, width=100, force_terminal=False),
        config_path=cfg_path,
        prompt_fn=record_prompt,
    )
    assert ok is True
    out = buf.getvalue()
    assert "openbag setup --advanced" in out
    assert "recommend matching issues and repositories" in out
    assert seen_prompts == [
        "Preferred programming languages (comma-separated)",
        "Default Ollama LLM model",
        f"Save configuration to {cfg_path}? [Y/n]",
    ]

    # --advanced via CLI shows all 7 prompts
    runner = CliRunner()
    adv_res = runner.invoke(app, ["setup", "--advanced"], input="\n\n\n\n\n\n\ny\n")
    assert adv_res.exit_code == 0
    assert "Developer experience level" in adv_res.stdout
    assert "Known skills & technologies" in adv_res.stdout
    assert "Ollama endpoint URL" in adv_res.stdout
    assert "Embedding model" in adv_res.stdout
    assert "GitHub personal access token" in adv_res.stdout


def test_setup_summary_embedding_hint_and_optional_github_info(monkeypatch, tmp_path: Path) -> None:
    """Shows auto-download hint for uncached embeddings and neutral info for skipped GitHub."""
    import re

    import httpx

    cfg_path = tmp_path / "config.env"
    monkeypatch.setenv("OPENBAG_CONFIG_FILE", str(cfg_path))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "empty_hf"))
    monkeypatch.delenv("OPENBAG_GITHUB_TOKEN", raising=False)
    monkeypatch.setattr("openbag.cli.setup.OllamaClient.list_models", lambda self: [])
    monkeypatch.setattr(
        httpx,
        "get",
        lambda url, timeout=2.0: (_ for _ in ()).throw(httpx.ConnectError("offline")),
    )

    answers = iter(["skip", "skip", "y"])
    buf = StringIO()
    ok = run_setup_wizard(
        console=Console(file=buf, width=100, force_terminal=False),
        config_path=cfg_path,
        prompt_fn=lambda label, default: next(answers),
    )
    assert ok is True
    out = buf.getvalue()
    assert "⚠ Embedding model (" in out
    assert "Will download automatically on first 'openbag analyze'" in out
    assert "openbag analyze ." in out
    assert "ℹ GitHub authentication skipped (optional for public repos)" in out
    assert "⚠ GitHub authentication skipped" not in out
    assert not re.search(r"[⚠✓ℹ]\S", out)


def test_setup_review_table_shows_updates_and_unchanged_defaults_note(
    monkeypatch, tmp_path: Path
) -> None:
    """Review table displays updated keys and a dimmed note clarifying unchanged defaults."""
    import httpx

    cfg_path = tmp_path / "config.env"
    monkeypatch.setenv("OPENBAG_CONFIG_FILE", str(cfg_path))
    monkeypatch.delenv("OPENBAG_DEV_LANGUAGES", raising=False)
    monkeypatch.delenv("OPENBAG_OLLAMA_MODEL", raising=False)
    monkeypatch.setattr("openbag.cli.setup.OllamaClient.list_models", lambda self: [])
    monkeypatch.setattr(
        httpx,
        "get",
        lambda url, timeout=2.0: (_ for _ in ()).throw(httpx.ConnectError("offline")),
    )

    buf = StringIO()
    answers = iter(["Python", "llama3.2", "y"])
    ok = run_setup_wizard(
        console=Console(file=buf, width=120, force_terminal=False),
        config_path=cfg_path,
        prompt_fn=lambda label, default: next(answers),
    )
    assert ok is True
    out = buf.getvalue()
    assert "Review Configuration Changes" in out
    assert "OPENBAG_DEV_LANGUAGES" in out
    assert "Existing/default values not listed above are kept unchanged in config.env" in out
    assert "experience=beginner" in out
    assert "endpoint=http://localhost:11434" in out
    assert "embedding=BAAI/bge-small-en-v1.5" in out
