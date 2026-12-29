"""Tests for OpenBag configuration loading and masking."""

from __future__ import annotations

from pathlib import Path

from openbag.config import DifficultyLevel, OpenBagSettings, get_settings


def test_default_settings(monkeypatch, tmp_path: Path) -> None:
    """Defaults match local-first Ollama configuration."""
    monkeypatch.chdir(tmp_path)
    settings = OpenBagSettings(_env_file=None)

    assert settings.llm_provider == "ollama"
    assert settings.ollama_base_url == "http://localhost:11434"
    assert settings.ollama_model == "llama3.2"
    assert settings.retrieval_top_k == 5
    assert settings.github_token is None
    assert settings.developer_profile.experience == DifficultyLevel.BEGINNER


def test_env_overrides_and_secret_masking(monkeypatch, tmp_path: Path) -> None:
    """Environment variables override defaults and secrets are masked in summaries."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENBAG_OLLAMA_MODEL", "qwen2.5-coder")
    monkeypatch.setenv("OPENBAG_RETRIEVAL_TOP_K", "8")
    monkeypatch.setenv("OPENBAG_GITHUB_TOKEN", "ghp_supersecret123")
    monkeypatch.setenv("OPENBAG_DEV_EXPERIENCE", "intermediate")

    settings = get_settings()
    summary = settings.masked_summary()

    assert settings.ollama_model == "qwen2.5-coder"
    assert settings.retrieval_top_k == 8
    assert settings.developer_profile.experience == DifficultyLevel.INTERMEDIATE
    assert summary["github_token"] == "*** (configured)"
    assert "ghp_supersecret123" not in str(summary)
