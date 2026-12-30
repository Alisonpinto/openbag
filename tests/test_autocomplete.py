"""Tests for Issue #11 interactive Tab autocomplete, command history, and typo suggestions."""

from __future__ import annotations

from io import StringIO
from pathlib import Path

from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document
from rich.console import Console
from typer.testing import CliRunner

from openbag.cli.completer import (
    SLASH_COMMANDS,
    CommandHistory,
    OpenBagCompleter,
    suggest_similar_commands,
)
from openbag.cli.interactive import (
    InteractiveState,
    handle_interactive_input,
    run_interactive_shell,
)
from openbag.main import app


def _complete(completer: OpenBagCompleter, text: str) -> list[str]:
    doc = Document(text=text, cursor_position=len(text))
    event = CompleteEvent(completion_requested=True)
    return [c.text for c in completer.get_completions(doc, event)]


def test_slash_command_tab_completion_variants() -> None:
    """Supports empty input, partial matching, multiple matches, and ignores plain questions."""
    completer = OpenBagCompleter()

    # Empty input shows all slash commands
    empty_comps = _complete(completer, "")
    assert len(empty_comps) == len(SLASH_COMMANDS)
    assert "/analyse" in empty_comps
    assert "/start-contributing" in empty_comps

    # Partial single match
    assert _complete(completer, "/ana") == ["/analyse"]

    # Multiple matches
    ex_matches = _complete(completer, "/ex")
    assert ex_matches == ["/explain-issue", "/explain-symbol", "/exit"]

    # Full command name
    assert _complete(completer, "/help") == ["/help"]

    # Normal natural-language text does not trigger command completions
    assert _complete(completer, "How does authentication work?") == []


def test_argument_model_and_local_path_suggestions(tmp_path: Path) -> None:
    """Suggests installed Ollama models, CLI options, and local repository paths."""
    (tmp_path / "src").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / ".git").mkdir()
    (tmp_path / ".venv").mkdir()

    completer = OpenBagCompleter(
        model_lister=lambda: ["llama3.2:latest", "qwen2.5-coder:7b"],
        cwd=tmp_path,
    )

    # Model suggestions
    assert _complete(completer, "/model ") == ["llama3.2:latest", "qwen2.5-coder:7b"]
    assert _complete(completer, "/model qwen") == ["qwen2.5-coder:7b"]

    # Offline model fallback
    offline_completer = OpenBagCompleter(model_lister=lambda: [], cwd=tmp_path)
    assert _complete(offline_completer, "/model ") == ["llama3.2"]

    # Local path suggestions exclude ignored directories
    path_comps = _complete(completer, "/analyse ")
    assert "." in path_comps
    assert "src" in path_comps
    assert "docs" in path_comps
    assert ".git" not in path_comps
    assert ".venv" not in path_comps

    # Option and level suggestions
    assert "--level" in _complete(completer, "/issues ")
    assert _complete(completer, "/issues --level ") == ["beginner", "intermediate", "advanced"]
    assert "--min-score" in _complete(completer, "/recommend ")


def test_command_history_navigation_dedup_and_draft_preservation() -> None:
    """Up/Down history navigates cleanly, skips blanks/dups, and restores typed drafts."""
    history = CommandHistory(max_entries=10)
    history.store_string("   ")
    history.store_string("/analyse .")
    history.store_string("/analyse .")  # consecutive duplicate ignored
    history.store_string("/issues --level beginner")

    assert history.entries == ["/analyse .", "/issues --level beginner"]

    # Up arrow from a partial draft
    assert history.previous("/arch") == "/issues --level beginner"
    assert history.previous("/arch") == "/analyse ."
    assert history.previous("/arch") == "/analyse ."  # clamped at oldest

    # Down arrow restores newer entry, then partial draft
    assert history.next() == "/issues --level beginner"
    assert history.next() == "/arch"


def test_unknown_command_suggestions_and_clear_preserves_command_history(monkeypatch) -> None:
    """Unknown slash commands suggest closest matches; /clear keeps command history."""
    buf = StringIO()
    test_console = Console(file=buf, width=90, force_terminal=False)
    state = InteractiveState(model="llama3.2")
    state.command_history.store_string("/config")
    state.conversation.add_user_message("Hello")
    dispatched: list[list[str]] = []

    assert "Did you mean /architecture?" or suggest_similar_commands("/architecure") == [
        "/architecture"
    ]
    assert (
        handle_interactive_input("/architecure", test_console, dispatched.append, state=state)
        is True
    )
    out = buf.getvalue()
    assert "Unknown command: /architecure" in out
    assert "Did you mean /architecture?" in out
    assert dispatched == []

    monkeypatch.setattr("openbag.cli.interactive.OllamaClient.is_available", lambda self: False)
    assert handle_interactive_input("/clear", test_console, dispatched.append, state=state) is True
    assert len(state.conversation) == 0
    assert state.command_history.entries == ["/config"]


def test_ctrl_c_and_ctrl_d_handling_in_shell(monkeypatch) -> None:
    """Ctrl+C and Ctrl+D exit the interactive loop cleanly without tracebacks."""
    monkeypatch.setattr("openbag.cli.interactive.OllamaClient.is_available", lambda self: False)

    # Ctrl+D (EOF)
    runner = CliRunner()
    eof_res = runner.invoke(app, [], input="")
    assert eof_res.exit_code == 0
    assert "Goodbye." in eof_res.stdout

    # Ctrl+C (KeyboardInterrupt)
    buf = StringIO()
    test_console = Console(file=buf, width=90, force_terminal=False)

    def raise_ctrl_c(prompt: str = "") -> str:
        raise KeyboardInterrupt

    monkeypatch.setattr(test_console, "input", raise_ctrl_c)
    run_interactive_shell(test_console, app)
    assert "Goodbye." in buf.getvalue()
