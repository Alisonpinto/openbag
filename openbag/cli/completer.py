"""Interactive slash command registry, Tab completer, and command history."""

from __future__ import annotations

import difflib
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from prompt_toolkit.completion import CompleteEvent, Completer, Completion
from prompt_toolkit.document import Document
from prompt_toolkit.history import History

from openbag.config import get_settings
from openbag.llm import LLMError, OllamaClient
from openbag.repository.loader import DEFAULT_IGNORED_DIRS


@dataclass(frozen=True)
class SlashCommandSpec:
    """Single source of truth for interactive slash commands."""

    name: str
    usage: str
    description: str
    is_cli_subcommand: bool = True
    uses_active_model: bool = False


SLASH_COMMANDS: tuple[SlashCommandSpec, ...] = (
    SlashCommandSpec(
        name="help",
        usage="/help",
        description="Show available commands and shortcuts",
        is_cli_subcommand=False,
    ),
    SlashCommandSpec(
        name="analyse",
        usage="/analyse [target]",
        description="Analyse and index a local path or GitHub URL",
    ),
    SlashCommandSpec(
        name="architecture",
        usage="/architecture [target]",
        description="Generate repository architecture map and Mermaid diagram",
        uses_active_model=True,
    ),
    SlashCommandSpec(
        name="technologies",
        usage="/technologies [target]",
        description="Detect languages, frameworks, and dependencies",
    ),
    SlashCommandSpec(
        name="onboard",
        usage="/onboard [target]",
        description="Generate a new contributor onboarding guide",
        uses_active_model=True,
    ),
    SlashCommandSpec(
        name="start-contributing",
        usage="/start-contributing",
        description="Run the end-to-end contribution discovery workflow",
        uses_active_model=True,
    ),
    SlashCommandSpec(
        name="issues",
        usage="/issues [--level ...]",
        description="List and classify open GitHub issues",
        uses_active_model=True,
    ),
    SlashCommandSpec(
        name="explain-issue",
        usage="/explain-issue <num>",
        description="Explain a GitHub issue with grounded implementation guidance",
        uses_active_model=True,
    ),
    SlashCommandSpec(
        name="recommend",
        usage="/recommend",
        description="Get personalised issue recommendations",
        uses_active_model=True,
    ),
    SlashCommandSpec(
        name="ask",
        usage="/ask <question>",
        description="Ask a question about the analysed repository",
        uses_active_model=True,
    ),
    SlashCommandSpec(
        name="explain-symbol",
        usage="/explain-symbol <name>",
        description="Explain a specific function or class",
        uses_active_model=True,
    ),
    SlashCommandSpec(
        name="model",
        usage="/model [name]",
        description="Show installed Ollama models or switch the active model",
        is_cli_subcommand=False,
    ),
    SlashCommandSpec(
        name="retry",
        usage="/retry",
        description="Retry connection to the Ollama server",
        is_cli_subcommand=False,
    ),
    SlashCommandSpec(
        name="config",
        usage="/config",
        description="Show active OpenBag configuration",
    ),
    SlashCommandSpec(
        name="setup",
        usage="/setup [--check]",
        description="Run the interactive first-time setup wizard",
    ),
    SlashCommandSpec(
        name="clear",
        usage="/clear",
        description="Clear conversation history and redraw the welcome header",
        is_cli_subcommand=False,
    ),
    SlashCommandSpec(
        name="exit",
        usage="/exit",
        description="Exit OpenBag",
        is_cli_subcommand=False,
    ),
)

COMMAND_SPEC_MAP: dict[str, SlashCommandSpec] = {spec.name: spec for spec in SLASH_COMMANDS}

_COMMAND_OPTIONS: dict[str, tuple[tuple[str, str], ...]] = {
    "issues": (
        ("--level", "Filter by difficulty (beginner, intermediate, advanced)"),
        ("--limit", "Maximum number of issues to fetch"),
        ("--repo", "Local Git path, GitHub URL, or owner/repo"),
    ),
    "recommend": (
        ("--level", "Filter by difficulty (beginner, intermediate, advanced)"),
        ("--language", "Override preferred language"),
        ("--experience", "Override experience level"),
        ("--min-score", "Minimum match score (0.0 to 1.0)"),
        ("--limit", "Maximum recommendations to display"),
        ("--repo", "Target repository"),
    ),
    "start-contributing": (
        ("--level", "Filter by difficulty (beginner, intermediate, advanced)"),
        ("--language", "Filter or override language"),
        ("--experience", "Override experience level"),
        ("--limit", "Maximum recommendations to display"),
        ("--repo", "Target repository"),
        ("--no-ai", "Run offline heuristic mode"),
    ),
    "explain-issue": (
        ("--repo", "Local Git path, GitHub URL, or owner/repo"),
        ("--format", "Output format (terminal or markdown)"),
        ("--output", "Save guidance to file"),
        ("--no-ai", "Use deterministic offline guidance"),
    ),
}


def suggest_similar_commands(unknown_cmd: str, max_suggestions: int = 3) -> list[str]:
    """Return closest matching slash commands for an unknown command."""
    cleaned = unknown_cmd.lstrip("/").lower()
    if not cleaned:
        return []
    names = [spec.name for spec in SLASH_COMMANDS]
    prefix_matches = [n for n in names if n.startswith(cleaned)]
    fuzzy_matches = difflib.get_close_matches(cleaned, names, n=max_suggestions, cutoff=0.5)
    combined: list[str] = []
    for item in prefix_matches + fuzzy_matches:
        slash_form = f"/{item}"
        if slash_form not in combined:
            combined.append(slash_form)
    return combined[:max_suggestions]


class CommandHistory(History):
    """Session command history with deduplication, limit, and draft preservation."""

    def __init__(self, max_entries: int = 500) -> None:
        super().__init__()
        self.max_entries = max_entries
        self._entries: list[str] = []
        self._cursor: int | None = None
        self._draft: str = ""

    def load_history_strings(self) -> list[str]:
        """Return history strings in reverse chronological order for prompt_toolkit."""
        return list(reversed(self._entries))

    def store_string(self, string: str) -> None:
        """Store a non-empty command, avoiding consecutive duplicates."""
        cleaned = string.strip()
        if not cleaned:
            return
        if self._entries and self._entries[-1] == cleaned:
            self._cursor = None
            self._draft = ""
            return
        self._entries.append(cleaned)
        if len(self._entries) > self.max_entries:
            self._entries = self._entries[-self.max_entries :]
        self._cursor = None
        self._draft = ""

    @property
    def entries(self) -> list[str]:
        """Return stored commands in chronological order."""
        return list(self._entries)

    def previous(self, current_input: str = "") -> str:
        """Move up to the previous command while preserving the current draft."""
        if not self._entries:
            return current_input
        if self._cursor is None:
            self._draft = current_input
            self._cursor = len(self._entries) - 1
        elif self._cursor > 0:
            self._cursor -= 1
        return self._entries[self._cursor]

    def next(self) -> str:
        """Move down to the next command, restoring the draft at the bottom."""
        if self._cursor is None:
            return self._draft
        if self._cursor < len(self._entries) - 1:
            self._cursor += 1
            return self._entries[self._cursor]
        self._cursor = None
        return self._draft


class OpenBagCompleter(Completer):
    """Non-blocking Tab completer for slash commands and command arguments."""

    def __init__(
        self,
        model_lister: Callable[[], list[str]] | None = None,
        cwd: Path | None = None,
        cache_ttl: float = 5.0,
    ) -> None:
        self._model_lister = model_lister
        self._cwd = cwd
        self._cache_ttl = cache_ttl
        self._cached_models: list[str] = []
        self._cache_time: float = 0.0

    def _get_models(self) -> list[str]:
        now = time.monotonic()
        if now - self._cache_time < self._cache_ttl and self._cached_models:
            return self._cached_models

        if self._model_lister is not None:
            try:
                self._cached_models = self._model_lister()
                self._cache_time = now
                return self._cached_models
            except Exception:
                return []

        settings = get_settings()
        try:
            client = OllamaClient(
                base_url=settings.ollama_base_url,
                model=settings.ollama_model,
                timeout=0.25,
            )
            self._cached_models = client.list_models()
            self._cache_time = now
            return self._cached_models
        except LLMError:
            return []

    def _local_dir_suggestions(self, prefix: str) -> list[str]:
        root = self._cwd or Path.cwd()
        results: list[str] = []
        if ".".startswith(prefix):
            results.append(".")

        try:
            base_dir = root
            name_prefix = prefix
            if "/" in prefix:
                parent_part, name_prefix = prefix.rsplit("/", 1)
                candidate_dir = root / parent_part
                if candidate_dir.is_dir():
                    base_dir = candidate_dir
            for entry in sorted(base_dir.iterdir(), key=lambda p: p.name.lower()):
                if not entry.is_dir() or entry.name in DEFAULT_IGNORED_DIRS:
                    continue
                if entry.name.startswith(".") and not name_prefix.startswith("."):
                    continue
                rel = entry.relative_to(root).as_posix()
                if rel.startswith(prefix):
                    results.append(rel)
                if len(results) >= 12:
                    break
        except OSError:
            pass
        return results

    def get_completions(
        self,
        document: Document,
        complete_event: CompleteEvent,
    ) -> Iterable[Completion]:
        text = document.text_before_cursor
        stripped = text.lstrip()

        # Empty input -> show all available slash commands
        if not stripped:
            for spec in SLASH_COMMANDS:
                yield Completion(
                    f"/{spec.name}",
                    start_position=0,
                    display_meta=spec.description,
                )
            return

        # Do not interfere with normal natural-language questions
        if not stripped.startswith("/"):
            return

        # Completing slash command name itself
        if " " not in stripped:
            partial = stripped[1:].lower()
            for spec in SLASH_COMMANDS:
                if spec.name.startswith(partial):
                    yield Completion(
                        f"/{spec.name}",
                        start_position=-len(stripped),
                        display_meta=spec.description,
                    )
            return

        # Completing arguments after `/<command> `
        cmd_part, arg_part = stripped.split(" ", 1)
        cmd_name = cmd_part[1:].lower()
        last_token = arg_part.split(" ")[-1] if not arg_part.endswith(" ") else ""

        if cmd_name == "model":
            models = self._get_models()
            if models:
                for model_name in models:
                    if model_name.startswith(last_token):
                        yield Completion(
                            model_name,
                            start_position=-len(last_token),
                            display_meta="Installed Ollama model",
                        )
            elif not last_token:
                yield Completion(
                    "llama3.2",
                    start_position=0,
                    display_meta="Example model (Ollama offline or none installed)",
                )
            return

        if cmd_name in {"analyse", "architecture", "technologies", "onboard"}:
            for path_str in self._local_dir_suggestions(last_token):
                yield Completion(
                    path_str,
                    start_position=-len(last_token),
                    display_meta="Local repository path",
                )
            return

        if cmd_name == "explain-issue" and not last_token:
            yield Completion(
                "",
                start_position=0,
                display_meta="Enter a GitHub issue number (e.g. 42) or --repo",
            )

        if cmd_name in _COMMAND_OPTIONS:
            tokens = arg_part.split()
            if tokens and tokens[-1] == "--level" and arg_part.endswith(" "):
                for lvl in ("beginner", "intermediate", "advanced"):
                    yield Completion(lvl, start_position=0, display_meta="Difficulty level")
                return
            for opt, desc in _COMMAND_OPTIONS[cmd_name]:
                if opt.startswith(last_token):
                    yield Completion(opt, start_position=-len(last_token), display_meta=desc)
