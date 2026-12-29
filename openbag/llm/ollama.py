"""Ollama local LLM client and error handling."""

from __future__ import annotations

from typing import Protocol

import httpx

from openbag.config import get_settings


class LLMError(RuntimeError):
    """Raised when LLM inference or connectivity fails."""


class LLMProvider(Protocol):
    """Protocol for language model providers."""

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        """Generate a response for a user prompt and optional system prompt."""


class OllamaClient:
    """HTTP client for local Ollama inference."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 120.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        settings = get_settings()
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.model = model or settings.ollama_model
        self.timeout = timeout
        self._http_client = http_client

    def _get_client(self) -> tuple[httpx.Client, bool]:
        if self._http_client is not None:
            return self._http_client, False
        return httpx.Client(timeout=self.timeout), True

    def is_available(self) -> bool:
        """Return True if the Ollama server responds on `/api/tags`."""
        client, should_close = self._get_client()
        try:
            response = client.get(f"{self.base_url}/api/tags")
            return response.status_code == 200
        except httpx.HTTPError:
            return False
        finally:
            if should_close:
                client.close()

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        """Send a chat completion request to Ollama and return the generated text."""
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
        }

        client, should_close = self._get_client()
        try:
            response = client.post(f"{self.base_url}/api/chat", json=payload)
            response.raise_for_status()
            data = response.json()
        except httpx.ConnectError as exc:
            raise LLMError(
                f"Cannot connect to Ollama at {self.base_url}. Is `ollama serve` running?"
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMError(
                f"Ollama request timed out after {self.timeout:.0f}s for model '{self.model}'."
            ) from exc
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                raise LLMError(
                    f"Model '{self.model}' not found in Ollama. Run `ollama pull {self.model}`."
                ) from exc
            raise LLMError(
                f"Ollama HTTP {exc.response.status_code} error: {exc.response.text}"
            ) from exc
        except ValueError as exc:
            raise LLMError("Received invalid JSON response from Ollama.") from exc
        finally:
            if should_close:
                client.close()

        content = data.get("message", {}).get("content")
        if not isinstance(content, str) or not content.strip():
            raise LLMError("Ollama returned an empty response.")
        return content.strip()
