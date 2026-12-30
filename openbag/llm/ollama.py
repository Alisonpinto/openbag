"""Ollama local LLM client and error handling."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Protocol

import httpx

from openbag.config import get_settings
from openbag.security import redact_secrets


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

    def list_models(self) -> list[str]:
        """Return the list of installed model names from Ollama `/api/tags`."""
        client, should_close = self._get_client()
        try:
            response = client.get(f"{self.base_url}/api/tags")
            response.raise_for_status()
            data = response.json()
        except httpx.ConnectError as exc:
            raise LLMError(
                f"Cannot connect to Ollama at {self.base_url}. Is `ollama serve` running?"
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMError(
                f"Timed out connecting to Ollama at {self.base_url} after {self.timeout:.0f}s."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise LLMError(
                f"Ollama HTTP {exc.response.status_code} error: {redact_secrets(exc.response.text)}"
            ) from exc
        except ValueError as exc:
            raise LLMError("Received invalid JSON response from Ollama `/api/tags`.") from exc
        finally:
            if should_close:
                client.close()

        raw_models = data.get("models")
        if not isinstance(raw_models, list):
            raise LLMError("Unexpected response format from Ollama `/api/tags`.")

        return [
            str(item["name"])
            for item in raw_models
            if isinstance(item, dict) and isinstance(item.get("name"), str)
        ]

    def is_model_available(
        self,
        model: str | None = None,
        installed_models: list[str] | None = None,
    ) -> bool:
        """Check whether the target model is installed in Ollama."""
        target = model or self.model
        models = installed_models if installed_models is not None else self.list_models()
        for installed in models:
            if installed == target:
                return True
            if ":" not in target and installed == f"{target}:latest":
                return True
        return False

    def _missing_model_message(
        self,
        target: str,
        installed_models: list[str] | None = None,
    ) -> str:
        msg = f"Model '{target}' is not installed.\nRun: ollama pull {target}"
        if installed_models:
            msg += f"\nAvailable models: {', '.join(installed_models)}"
        elif installed_models is not None:
            msg += "\nAvailable models: none installed yet"
        return msg

    def ensure_model_available(self, model: str | None = None) -> None:
        """Verify that the target model is installed, or raise a helpful LLMError."""
        target = model or self.model
        installed = self.list_models()
        if not self.is_model_available(target, installed_models=installed):
            raise LLMError(self._missing_model_message(target, installed_models=installed))

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        """Send a chat completion request to Ollama and return the generated text."""
        messages = self._build_messages(prompt, system_prompt=system_prompt, history=history)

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
                installed: list[str] | None = None
                try:
                    installed = self.list_models()
                except LLMError:
                    installed = None
                raise LLMError(
                    self._missing_model_message(self.model, installed_models=installed)
                ) from exc
            raise LLMError(
                f"Ollama HTTP {exc.response.status_code} error: {redact_secrets(exc.response.text)}"
            ) from exc
        except ValueError as exc:
            raise LLMError("Received invalid JSON response from Ollama.") from exc
        finally:
            if should_close:
                client.close()

        if not isinstance(data, dict):
            raise LLMError("Received invalid response structure from Ollama.")
        content = data.get("message", {}).get("content")
        if not isinstance(content, str) or not content.strip():
            raise LLMError("Ollama returned an empty response.")
        return content.strip()

    @staticmethod
    def _build_messages(
        prompt: str,
        system_prompt: str | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> list[dict[str, str]]:
        """Assemble `/api/chat` messages with optional system prompt and history."""
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if history:
            for item in history:
                role = item.get("role")
                content = item.get("content", "")
                if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
                    messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": prompt})
        return messages

    def stream_generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> Iterator[str]:
        """Stream chat completion tokens incrementally from Ollama `/api/chat`."""
        messages = self._build_messages(prompt, system_prompt=system_prompt, history=history)

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
        }

        client, should_close = self._get_client()
        yielded_any = False
        try:
            with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as response:
                if response.status_code == 404:
                    installed: list[str] | None = None
                    try:
                        installed = self.list_models()
                    except LLMError:
                        installed = None
                    raise LLMError(
                        self._missing_model_message(self.model, installed_models=installed)
                    )
                response.raise_for_status()

                for raw_line in response.iter_lines():
                    if not raw_line or not raw_line.strip():
                        continue
                    try:
                        chunk = json.loads(raw_line)
                    except ValueError as exc:
                        raise LLMError("Received malformed JSON chunk from Ollama.") from exc

                    if not isinstance(chunk, dict):
                        raise LLMError("Received invalid chunk structure from Ollama.")
                    if "error" in chunk:
                        raise LLMError(f"Ollama error: {chunk['error']}")

                    message = chunk.get("message")
                    content = message.get("content") if isinstance(message, dict) else None
                    if isinstance(content, str) and content:
                        yielded_any = True
                        yield content

                    if chunk.get("done") is True:
                        break
        except httpx.ConnectError as exc:
            raise LLMError(
                f"Cannot connect to Ollama at {self.base_url}. Is `ollama serve` running?"
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMError(
                f"Ollama request timed out after {self.timeout:.0f}s for model '{self.model}'."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise LLMError(
                f"Ollama HTTP {exc.response.status_code} error: {redact_secrets(exc.response.text)}"
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMError(
                f"Connection interrupted while streaming from Ollama: {redact_secrets(str(exc))}"
            ) from exc
        finally:
            if should_close:
                client.close()

        if not yielded_any:
            raise LLMError("Ollama returned an empty response.")
