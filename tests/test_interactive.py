"""Tests for the Claude Code-inspired interactive welcome interface and REPL."""

from __future__ import annotations

from io import StringIO
from pathlib import Path

from rich.console import Console
from typer.testing import CliRunner

from openbag import __version__
from openbag.cli.interactive import handle_interactive_input, render_welcome
from openbag.main import app


def test_render_welcome_responsive_and_offline_status(tmp_path: Path) -> None:
    """Welcome screen displays branding, model status, prompt, and adapts to terminal width."""
    wide_buf = StringIO()
    wide_console = Console(file=wide_buf, width=100, force_terminal=False)
    render_welcome(wide_console, cwd=tmp_path, ollama_available=False)
    wide_out = wide_buf.getvalue()

    assert "██████╗" in wide_out
    assert f"v{__version__}" in wide_out
    assert "Your Open-Source Contribution Companion" in wide_out
    assert "offline" in wide_out
    assert "ollama serve" in wide_out
    assert "Type your question or command..." in wide_out
    assert "Enter submit" in wide_out

    narrow_buf = StringIO()
    narrow_console = Console(file=narrow_buf, width=52, force_terminal=False)
    render_welcome(narrow_console, cwd=tmp_path, ollama_available=True)
    narrow_out = narrow_buf.getvalue()

    assert "OPENBAG" in narrow_out
    assert "connected" in narrow_out
    assert "/help commands" in narrow_out


def test_handle_interactive_input_commands_and_exit() -> None:
    """Interactive handler dispatches slash commands, subcommands, help, and exit."""
    buf = StringIO()
    test_console = Console(file=buf, width=90, force_terminal=False)
    dispatched: list[list[str]] = []

    assert handle_interactive_input("/help", test_console, dispatched.append) is True
    assert "/analyse" in buf.getvalue()

    assert handle_interactive_input("/config", test_console, dispatched.append) is True
    assert (
        handle_interactive_input("issues --level beginner", test_console, dispatched.append) is True
    )
    assert dispatched == [["config"], ["issues", "--level", "beginner"]]

    assert handle_interactive_input("/exit", test_console, dispatched.append) is False
    assert handle_interactive_input("quit", test_console, dispatched.append) is False


def test_default_openbag_launch_enters_interactive_welcome(monkeypatch) -> None:
    """Running `openbag` with no arguments launches the interactive welcome interface."""
    monkeypatch.setattr("openbag.cli.interactive.OllamaClient.is_available", lambda self: False)
    runner = CliRunner()
    result = runner.invoke(app, [], input="/exit\n")

    assert result.exit_code == 0
    assert "Your Open-Source Contribution Companion" in result.stdout
    assert "Type your question or command..." in result.stdout
    assert "Goodbye." in result.stdout
