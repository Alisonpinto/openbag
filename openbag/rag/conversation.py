"""In-memory conversation history management for multi-turn repository Q&A."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from openbag.config import get_settings


class ConversationMessage(BaseModel):
    """A single user or assistant message in an active conversation."""

    role: Literal["user", "assistant"]
    content: str


class ConversationManager:
    """Manages bounded, local-only in-memory conversation history."""

    def __init__(
        self,
        max_pairs: int | None = None,
        max_chars: int | None = None,
        max_message_chars: int = 2000,
    ) -> None:
        settings = get_settings()
        self.max_pairs = settings.max_history_pairs if max_pairs is None else max_pairs
        self.max_chars = settings.max_history_chars if max_chars is None else max_chars
        self.max_message_chars = max_message_chars
        self._messages: list[ConversationMessage] = []

    @property
    def messages(self) -> list[ConversationMessage]:
        """Return a shallow copy of stored messages in chronological order."""
        return list(self._messages)

    def __len__(self) -> int:
        return len(self._messages)

    def _normalize(self, content: str) -> str:
        cleaned = content.strip()
        if len(cleaned) > self.max_message_chars:
            return cleaned[: self.max_message_chars].rstrip() + "..."
        return cleaned

    def _trim(self) -> None:
        max_messages = self.max_pairs * 2
        if max_messages == 0:
            self._messages.clear()
            return
        if len(self._messages) > max_messages:
            self._messages = self._messages[-max_messages:]

    def add_user_message(self, content: str) -> None:
        """Append a non-empty user message to the conversation."""
        cleaned = self._normalize(content)
        if not cleaned:
            return
        self._messages.append(ConversationMessage(role="user", content=cleaned))
        self._trim()

    def add_assistant_message(self, content: str) -> None:
        """Append a non-empty completed assistant message to the conversation."""
        cleaned = self._normalize(content)
        if not cleaned:
            return
        self._messages.append(ConversationMessage(role="assistant", content=cleaned))
        self._trim()

    def get_history(
        self,
        max_pairs: int | None = None,
        max_chars: int | None = None,
    ) -> list[dict[str, str]]:
        """Return recent messages formatted for Ollama `/api/chat`, within limits."""
        pair_limit = self.max_pairs if max_pairs is None else max_pairs
        char_limit = self.max_chars if max_chars is None else max_chars
        if pair_limit <= 0 or char_limit <= 0 or not self._messages:
            return []

        candidates = self._messages[-(pair_limit * 2) :]
        selected_reversed: list[dict[str, str]] = []
        used_chars = 0

        for msg in reversed(candidates):
            msg_len = len(msg.content)
            if selected_reversed and used_chars + msg_len > char_limit:
                break
            if not selected_reversed and msg_len > char_limit:
                selected_reversed.append({"role": msg.role, "content": msg.content[:char_limit]})
                break
            selected_reversed.append({"role": msg.role, "content": msg.content})
            used_chars += msg_len

        selected_reversed.reverse()
        return selected_reversed

    def last_user_message(self) -> str | None:
        """Return the most recent user message, if any."""
        for msg in reversed(self._messages):
            if msg.role == "user":
                return msg.content
        return None

    def clear(self) -> None:
        """Clear all stored conversation messages."""
        self._messages.clear()
