"""Optional live integration tests against a running local Ollama server."""

from __future__ import annotations

import os

import pytest

from openbag.config import get_settings
from openbag.llm import LLMError, OllamaClient

pytestmark = [pytest.mark.integration, pytest.mark.live, pytest.mark.ollama]


def _get_live_client() -> OllamaClient:
    model = os.environ.get("OPENBAG_TEST_OLLAMA_MODEL") or get_settings().ollama_model
    client = OllamaClient(model=model, timeout=30.0)
    if not client.is_available():
        pytest.skip(f"Ollama service unavailable at {client.base_url}.")
    installed = client.list_models()
    if not client.is_model_available(model, installed_models=installed):
        pytest.skip(f"Ollama model '{model}' is not installed (run: ollama pull {model}).")
    return client


def test_live_ollama_connection_models_and_generation() -> None:
    """Verifies live Ollama model listing, non-streaming, and streaming generation."""
    client = _get_live_client()
    models = client.list_models()
    assert len(models) >= 1

    reply = client.generate("Reply with the single word: OK")
    assert reply.strip()

    tokens = list(client.stream_generate("Reply with the single word: OK"))
    assert "".join(tokens).strip()


def test_live_ollama_missing_model_and_bad_port_errors() -> None:
    """Verifies live missing-model error and connection refusal error."""
    _get_live_client()

    missing = OllamaClient(model="openbag-nonexistent-model-xyz", timeout=10.0)
    with pytest.raises(LLMError, match="ollama pull openbag-nonexistent-model-xyz"):
        missing.generate("hi")

    bad_port = OllamaClient(base_url="http://127.0.0.1:59999", timeout=1.0)
    with pytest.raises(LLMError, match="Cannot connect to Ollama"):
        bad_port.generate("hi")
