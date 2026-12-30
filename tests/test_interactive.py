"""Tests for the Claude Code-inspired interactive welcome interface and REPL."""

from __future__ import annotations

from io import StringIO
from pathlib import Path

from rich.console import Console
from typer.testing import CliRunner

from openbag import __version__
from openbag.cli.interactive import InteractiveState, handle_interactive_input, render_welcome
from openbag.cli.streaming import render_streaming_answer
from openbag.intelligence import FileReference
from openbag.llm import LLMError
from openbag.main import app
from openbag.vectorstore import StoredMatch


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
    assert "/retry" in wide_out
    assert "Type your question or command..." in wide_out
    assert "Enter submit" in wide_out

    narrow_buf = StringIO()
    narrow_console = Console(file=narrow_buf, width=52, force_terminal=False)
    render_welcome(narrow_console, cwd=tmp_path, ollama_available=True)
    narrow_out = narrow_buf.getvalue()

    assert "OPENBAG" in narrow_out
    assert "connected" in narrow_out
    assert "Tab complete" in narrow_out
    assert "/help" in narrow_out


def test_handle_interactive_input_commands_model_and_exit(monkeypatch) -> None:
    """Interactive handler dispatches slash commands, /model, /retry, and exit."""
    buf = StringIO()
    test_console = Console(file=buf, width=90, force_terminal=False)
    dispatched: list[list[str]] = []
    state = InteractiveState(model="llama3.2")

    assert handle_interactive_input("/help", test_console, dispatched.append, state=state) is True
    assert "/analyse" in buf.getvalue()
    assert "/model" in buf.getvalue()
    assert "/retry" in buf.getvalue()

    monkeypatch.setattr(
        "openbag.cli.interactive.OllamaClient.list_models",
        lambda self: ["llama3.2:latest"],
    )
    assert (
        handle_interactive_input(
            "/model qwen2.5-coder", test_console, dispatched.append, state=state
        )
        is True
    )
    assert state.model == "qwen2.5-coder"
    assert "ollama pull qwen2.5-coder" in buf.getvalue()

    assert (
        handle_interactive_input(
            '/ask "How does this work?"', test_console, dispatched.append, state=state
        )
        is True
    )
    assert dispatched[-1] == ["ask", "How does this work?", "--model", "qwen2.5-coder"]

    assert (
        handle_interactive_input(
            "issues --level beginner", test_console, dispatched.append, state=state
        )
        is True
    )
    assert dispatched[-1] == ["issues", "--level", "beginner", "--model", "qwen2.5-coder"]

    assert handle_interactive_input("/exit", test_console, dispatched.append, state=state) is False
    assert handle_interactive_input("quit", test_console, dispatched.append, state=state) is False


def test_interactive_offline_retry_and_question_fallback(monkeypatch) -> None:
    """Offline /retry and repository questions show helpful guidance without crashing."""
    buf = StringIO()
    test_console = Console(file=buf, width=90, force_terminal=False)
    state = InteractiveState(model="llama3.2")

    def offline_list_models(self):
        raise LLMError("Cannot connect to Ollama at http://localhost:11434.")

    monkeypatch.setattr("openbag.cli.interactive.OllamaClient.list_models", offline_list_models)
    assert handle_interactive_input("/retry", test_console, lambda _: None, state=state) is True
    assert "Ollama Offline" in buf.getvalue()

    monkeypatch.setattr(
        "openbag.cli.interactive.RAGPipeline.retrieve_context",
        lambda self, repo_name, query, top_k=5: [
            StoredMatch(
                chunk_id="app.py:1-5:0",
                content="def main(): pass",
                file_path="app.py",
                language="python",
                start_line=1,
                end_line=5,
            )
        ],
    )

    def offline_stream_ask(self, repo_name, question, top_k=None, conversation=None):
        def _err_gen():
            raise LLMError("Cannot connect to Ollama")
            yield ""

        return [
            FileReference(
                file_path="app.py",
                start_line=1,
                end_line=5,
            )
        ], _err_gen()

    monkeypatch.setattr(
        "openbag.cli.interactive.RepositoryAnalyzer.stream_ask_repository",
        offline_stream_ask,
    )
    assert (
        handle_interactive_input("Where is main?", test_console, lambda _: None, state=state)
        is True
    )
    assert "LLM Inference Error" in buf.getvalue()
    assert "app.py:1-5" in buf.getvalue()


def test_interactive_clear_resets_conversation_history(monkeypatch) -> None:
    """/clear resets conversation history without exiting the interactive session."""
    buf = StringIO()
    test_console = Console(file=buf, width=90, force_terminal=False)
    state = InteractiveState(model="llama3.2")
    state.conversation.add_user_message("Explain auth")
    state.conversation.add_assistant_message("Auth is in auth.py.")
    assert len(state.conversation) == 2

    monkeypatch.setattr("openbag.cli.interactive.OllamaClient.is_available", lambda self: False)
    assert handle_interactive_input("/clear", test_console, lambda _: None, state=state) is True
    assert len(state.conversation) == 0
    assert "Conversation history cleared." in buf.getvalue()


def test_render_streaming_answer_ctrl_c_and_midstream_error() -> None:
    """Ctrl+C and mid-stream errors close the stream cleanly and preserve generated text."""
    buf = StringIO()
    test_console = Console(file=buf, width=90, force_terminal=False)
    closed = False

    def interrupt_gen():
        nonlocal closed
        try:
            yield "Partial "
            raise KeyboardInterrupt
        finally:
            closed = True

    res = render_streaming_answer(test_console, interrupt_gen(), title="OpenBag")
    assert res.interrupted is True
    assert res.text == "Partial "
    assert closed is True
    assert "Generation interrupted." in buf.getvalue()

    err_buf = StringIO()
    err_console = Console(file=err_buf, width=90, force_terminal=False)

    def drop_gen():
        yield "First chunk "
        raise LLMError("Connection interrupted")

    err_res = render_streaming_answer(err_console, drop_gen(), title="OpenBag")
    assert err_res.error is not None
    assert err_res.text == "First chunk "
    assert "Stream Interrupted" in err_buf.getvalue()


def test_default_openbag_launch_enters_interactive_welcome(monkeypatch) -> None:
    """Running `openbag` with no arguments launches the interactive welcome interface."""
    monkeypatch.setattr("openbag.cli.interactive.OllamaClient.is_available", lambda self: False)
    runner = CliRunner()
    result = runner.invoke(app, [], input="/exit\n")

    assert result.exit_code == 0
    assert "Your Open-Source Contribution Companion" in result.stdout
    assert "Type your question or command..." in result.stdout
    assert "Goodbye." in result.stdout
