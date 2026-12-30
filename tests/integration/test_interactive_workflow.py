"""Integration tests for the complete interactive CLI workflow."""

from __future__ import annotations

from io import StringIO
from pathlib import Path

import pytest
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document
from rich.console import Console

from openbag.cli.completer import OpenBagCompleter
from openbag.cli.interactive import InteractiveState, handle_interactive_input, render_welcome
from openbag.main import app

pytestmark = pytest.mark.integration


def test_interactive_session_end_to_end_commands_history_and_completion(
    monkeypatch: pytest.MonkeyPatch,
    py_git_repo: Path,
    isolated_openbag_env: Path,
) -> None:
    """Exercises welcome setup tip, commands, completion, history, typo suggestion, and /clear."""
    monkeypatch.chdir(py_git_repo)
    monkeypatch.setattr("openbag.cli.interactive.OllamaClient.is_available", lambda self: False)
    monkeypatch.setattr(
        "openbag.cli.interactive.OllamaClient.list_models",
        lambda self: ["llama3.2:latest"],
    )

    buf = StringIO()
    test_console = Console(file=buf, width=96, force_terminal=False)
    render_welcome(test_console, cwd=py_git_repo, ollama_available=False)
    welcome_out = buf.getvalue()
    assert "OPENBAG" in welcome_out or "██████╗" in welcome_out
    assert "/setup" in welcome_out

    state = InteractiveState(model="llama3.2")

    def _runner(args: list[str]) -> None:
        app(args, prog_name="openbag", standalone_mode=False)

    # Exercise core slash commands, typo suggestion, /clear, and /exit
    for line in (
        "/help",
        "/config",
        "/architecture . --depth 2",
        "/technologies .",
        "/onboard .",
        "/model llama3.2:latest",
        "/architecure",
    ):
        state.command_history.store_string(line)
        assert handle_interactive_input(line, test_console, _runner, state=state) is True

    out = buf.getvalue()
    assert "Unknown command: /architecure" in out
    assert "Did you mean /architecture?" in out

    # Tab completion and Up/Down history work together
    completer = OpenBagCompleter(model_lister=lambda: ["llama3.2:latest"], cwd=py_git_repo)
    comps = [
        c.text
        for c in completer.get_completions(
            Document("/ana", 4), CompleteEvent(completion_requested=True)
        )
    ]
    assert comps == ["/analyse"]
    assert state.command_history.previous("/st") == "/architecure"
    assert state.command_history.next() == "/st"

    # /clear clears conversation without erasing command history
    state.conversation.add_user_message("Test question")
    assert handle_interactive_input("/clear", test_console, _runner, state=state) is True
    assert len(state.conversation) == 0
    assert len(state.command_history.entries) == 7

    # /exit terminates loop cleanly
    assert handle_interactive_input("/exit", test_console, _runner, state=state) is False
