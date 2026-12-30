"""Claude Code-inspired interactive welcome experience and REPL for OpenBag."""

from __future__ import annotations

import shlex
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import click
import typer
from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.styles import Style as PromptStyle
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from openbag import __version__
from openbag.cli.completer import (
    COMMAND_SPEC_MAP,
    SLASH_COMMANDS,
    CommandHistory,
    OpenBagCompleter,
    suggest_similar_commands,
)
from openbag.cli.streaming import render_streaming_answer
from openbag.config import get_settings, is_setup_completed
from openbag.github import GitHubServiceError, load_local_git_repository
from openbag.intelligence import RepositoryAnalyzer
from openbag.llm import LLMError, OllamaClient
from openbag.rag import ConversationManager, RAGPipeline

# Charcoal dark surface palette
_BG_SURFACE = "on #1c1c1e"
_BORDER_MUTED = "#3a3a3f"
_ACCENT = "#d97757"
_TEXT_PRIMARY = "#e5e7eb"
_TEXT_MUTED = "#9ca3af"

_KNOWN_SUBCOMMANDS = frozenset(spec.name for spec in SLASH_COMMANDS if spec.is_cli_subcommand)
_MODEL_AWARE_SUBCOMMANDS = frozenset(spec.name for spec in SLASH_COMMANDS if spec.uses_active_model)


@dataclass
class InteractiveState:
    """Mutable session state for the interactive OpenBag shell."""

    model: str
    conversation: ConversationManager = field(default_factory=ConversationManager)
    command_history: CommandHistory = field(default_factory=CommandHistory)


_WORDMARK_LINES = (
    (" ██████╗ ██████╗ ███████╗███╗   ██╗", "██████╗  █████╗  ██████╗ "),
    ("██╔═══██╗██╔══██╗██╔════╝████╗  ██║", "██╔══██╗██╔══██╗██╔════╝ "),
    ("██║   ██║██████╔╝█████╗  ██╔██╗ ██║", "██████╔╝███████║██║  ███╗"),
    ("██║   ██║██╔═══╝ ██╔══╝  ██║╚██╗██║", "██╔══██╗██╔══██║██║   ██║"),
    ("╚██████╔╝██║     ███████╗██║ ╚████║", "██████╔╝██║  ██║╚██████╔╝"),
    (" ╚═════╝ ╚═╝     ╚══════╝╚═╝  ╚═══╝", "╚═════╝ ╚═╝  ╚═╝ ╚═════╝ "),
)


def _format_cwd(cwd: Path | None = None) -> str:
    """Format the current working directory, collapsing home to `~`."""
    current = (cwd or Path.cwd()).resolve()
    home = Path.home().resolve()
    try:
        rel = current.relative_to(home)
        return "~" if str(rel) == "." else f"~/{rel}"
    except ValueError:
        return str(current)


def _check_ollama_status(base_url: str, model: str) -> tuple[bool, str]:
    """Perform a fast, non-blocking check for local Ollama availability."""
    client = OllamaClient(base_url=base_url, model=model, timeout=0.4)
    available = client.is_available()
    return available, model


def _build_wordmark(width: int) -> Text:
    """Build a responsive OPENBAG ASCII wordmark with warm coral accent details."""
    if width < 68:
        compact = Text()
        compact.append("OPEN", style=f"bold {_TEXT_PRIMARY}")
        compact.append("BAG", style=f"bold {_ACCENT}")
        return compact

    wordmark = Text()
    for idx, (left_part, right_part) in enumerate(_WORDMARK_LINES):
        if idx > 0:
            wordmark.append("\n")
        wordmark.append(left_part, style=f"bold {_TEXT_PRIMARY}")
        wordmark.append(right_part, style=f"bold {_ACCENT}")
    return wordmark


def render_welcome(
    console: Console,
    cwd: Path | None = None,
    ollama_available: bool | None = None,
    model: str | None = None,
) -> None:
    """Render the compact, responsive Claude Code-inspired welcome interface."""
    settings = get_settings()
    active_model = model or settings.ollama_model
    if ollama_available is None:
        ollama_available, model_name = _check_ollama_status(
            settings.ollama_base_url,
            active_model,
        )
    else:
        model_name = active_model

    width = max(50, min(console.width, 96))
    cwd_display = _format_cwd(cwd)
    if len(cwd_display) > width - 18:
        cwd_display = "..." + cwd_display[-(width - 21) :]

    status_dot = (
        "[#4ade80]● connected[/#4ade80]" if ollama_available else "[#fbbf24]○ offline[/#fbbf24]"
    )

    body = Table.grid(padding=(0, 0))
    body.add_column(overflow="fold")
    body.add_row(_build_wordmark(width))
    body.add_row(Text(""))
    body.add_row(
        Text.from_markup(
            f"[bold {_TEXT_PRIMARY}]OpenBag[/bold {_TEXT_PRIMARY}] "
            f"[{_TEXT_MUTED}]v{__version__}[/{_TEXT_MUTED}]  "
            f"[{_TEXT_MUTED}]·  Your Open-Source Contribution Companion[/{_TEXT_MUTED}]"
        )
    )
    body.add_row(
        Text.from_markup(
            f"[{_TEXT_MUTED}]Model:[/{_TEXT_MUTED}] "
            f"[{_TEXT_PRIMARY}]{model_name}[/{_TEXT_PRIMARY}] {status_dot}   "
            f"[{_TEXT_MUTED}]Dir:[/{_TEXT_MUTED}] "
            f"[{_TEXT_PRIMARY}]{cwd_display}[/{_TEXT_PRIMARY}]"
        )
    )

    console.print()
    console.print(
        Panel(
            body,
            border_style=_BORDER_MUTED,
            style=_BG_SURFACE,
            padding=(1, 2),
            width=width,
        )
    )
    console.print(
        f"  [{_TEXT_MUTED}]Welcome! Ask a question about this repository or run a command."
        f"[/{_TEXT_MUTED}]"
    )
    if not ollama_available:
        console.print(
            f"  [{_TEXT_MUTED}]Tip: Ollama is offline — start with "
            f"[bold]ollama serve[/bold] and run [bold]/retry[/bold].[/{_TEXT_MUTED}]"
        )
    if not is_setup_completed():
        console.print(
            f"  [{_TEXT_MUTED}]Tip: First time using OpenBag? Run [bold]/setup[/bold] "
            f"to configure your preferences.[/{_TEXT_MUTED}]"
        )
    console.print(Rule(style=_BORDER_MUTED), width=width)
    console.print(
        f"  [bold {_ACCENT}]❯[/bold {_ACCENT}] "
        f"[{_TEXT_MUTED}]Type your question or command...[/{_TEXT_MUTED}]"
    )
    console.print(Rule(style=_BORDER_MUTED), width=width)

    shortcuts = (
        "Enter submit · Tab complete · ↑↓ history · /help · /clear · Ctrl+C exit"
        if width >= 78
        else "Tab complete · /help · /clear · Ctrl+C exit"
    )
    console.print(f"  [{_TEXT_MUTED}]{shortcuts}[/{_TEXT_MUTED}]")
    console.print()


def _render_interactive_help(console: Console) -> None:
    """Display available interactive slash commands and repository Q&A usage."""
    table = Table(show_header=True, header_style=f"bold {_ACCENT}", border_style=_BORDER_MUTED)
    table.add_column("Input", style=f"bold {_TEXT_PRIMARY}")
    table.add_column("Action", style=_TEXT_MUTED)
    table.add_row("<question>", "Ask a natural-language question about the current repository")
    for spec in SLASH_COMMANDS:
        table.add_row(spec.usage, spec.description)
    console.print(table)


def _handle_retry(console: Console, state: InteractiveState) -> None:
    """Retry connecting to Ollama and report available models."""
    client = OllamaClient(model=state.model, timeout=1.0)
    try:
        installed = client.list_models()
    except LLMError as exc:
        console.print(
            Panel(
                f"{exc}\n\nStart Ollama with [bold]ollama serve[/bold] and "
                "run [bold]/retry[/bold].",
                title="Ollama Offline",
                border_style="yellow",
                style=_BG_SURFACE,
            )
        )
        return

    models_text = ", ".join(installed) if installed else "none installed yet"
    model_note = (
        "[#4ade80]installed[/#4ade80]"
        if client.is_model_available(state.model, installed_models=installed)
        else f"[#fbbf24]not installed (run: ollama pull {state.model})[/#fbbf24]"
    )
    console.print(
        Panel(
            f"[#4ade80]● Connected[/#4ade80] to Ollama at [bold]{client.base_url}[/bold]\n"
            f"Active model: [bold]{state.model}[/bold] ({model_note})\n"
            f"Available models: {models_text}",
            title="Ollama Status",
            border_style=_ACCENT,
            style=_BG_SURFACE,
        )
    )


def _handle_model_command(console: Console, state: InteractiveState, args: list[str]) -> None:
    """Display or switch the active Ollama model for the interactive session."""
    if not args:
        _handle_retry(console, state)
        return

    new_model = args[0]
    state.model = new_model
    console.print(
        f"  [{_TEXT_PRIMARY}]Active model set to [bold]{state.model}[/bold].[/{_TEXT_PRIMARY}]"
    )

    client = OllamaClient(model=state.model, timeout=1.0)
    try:
        installed = client.list_models()
    except LLMError:
        console.print(
            f"  [{_TEXT_MUTED}]Ollama is offline; '{state.model}' will be used once connected."
            f"[/{_TEXT_MUTED}]"
        )
        return

    if not client.is_model_available(state.model, installed_models=installed):
        console.print(
            Panel(
                client._missing_model_message(state.model, installed_models=installed),
                title="Model Not Installed",
                border_style="yellow",
                style=_BG_SURFACE,
            )
        )


def _handle_question(
    console: Console,
    question: str,
    model: str | None = None,
    conversation: ConversationManager | None = None,
) -> None:
    """Answer a repository question from the interactive prompt without auto-downloading."""
    cwd = Path.cwd()
    try:
        repo_name = load_local_git_repository(cwd).full_name
    except GitHubServiceError:
        console.print(
            Panel(
                "Current directory is not a Git repository.\n"
                "Run [bold]/analyse <github-url>[/bold] or launch OpenBag inside a Git repo.",
                title="No Repository",
                border_style="yellow",
                style=_BG_SURFACE,
            )
        )
        return

    pipeline = RAGPipeline()
    retrieval_query = pipeline._build_retrieval_query(question, conversation)
    matches = pipeline.retrieve_context(repo_name, retrieval_query)
    if not matches:
        console.print(
            Panel(
                f"No indexed chunks found for [bold]{repo_name}[/bold].\n"
                "Run [bold]/analyse .[/bold] first to index this repository.",
                title="Index Required",
                border_style="yellow",
                style=_BG_SURFACE,
            )
        )
        return

    llm = OllamaClient(model=model)
    analyzer = RepositoryAnalyzer(pipeline=pipeline, llm=llm)
    refs, token_stream = analyzer.stream_ask_repository(
        repo_name,
        question,
        conversation=conversation,
    )
    result = render_streaming_answer(
        console=console,
        token_stream=token_stream,
        title=f"OpenBag ({llm.model})",
        border_style=_ACCENT,
        panel_style=_BG_SURFACE,
    )
    if result.error is not None and not result.text:
        for ref in refs:
            console.print(f"  • [bold]{ref.format_location()}[/bold]")


def handle_interactive_input(
    raw_input: str,
    console: Console,
    app_runner: Callable[[list[str]], None],
    state: InteractiveState | None = None,
) -> bool:
    """Process one line of interactive input. Returns False when the session should exit."""
    active_state = state or InteractiveState(model=get_settings().ollama_model)
    stripped = raw_input.strip()
    if not stripped:
        return True

    lowered = stripped.lower()
    if lowered in {"exit", "quit", "/exit", "/quit", ":q"}:
        return False
    if lowered in {"/help", "help", "?"}:
        _render_interactive_help(console)
        return True
    if lowered in {"/clear", "clear"}:
        active_state.conversation.clear()
        console.clear()
        render_welcome(console, model=active_state.model)
        console.print(f"  [{_TEXT_MUTED}]Conversation history cleared.[/{_TEXT_MUTED}]")
        return True
    if lowered in {"/retry", "/connect"}:
        _handle_retry(console, active_state)
        return True

    # Support slash-prefixed commands or direct subcommand names
    command_text = stripped[1:] if stripped.startswith("/") else stripped
    try:
        tokens = shlex.split(command_text)
    except ValueError as exc:
        console.print(f"[red]Invalid command syntax:[/red] {exc}")
        return True

    if tokens and stripped.startswith("/") and tokens[0] == "model":
        _handle_model_command(console, active_state, tokens[1:])
        return True

    if tokens and stripped.startswith("/") and tokens[0] not in COMMAND_SPEC_MAP:
        unknown = f"/{tokens[0]}"
        console.print(f"[red]Unknown command:[/red] {unknown}")
        suggestions = suggest_similar_commands(tokens[0])
        if len(suggestions) == 1:
            console.print(f"[{_TEXT_MUTED}]Did you mean {suggestions[0]}?[/{_TEXT_MUTED}]")
        elif len(suggestions) > 1:
            console.print(
                f"[{_TEXT_MUTED}]Did you mean one of: {', '.join(suggestions)}?[/{_TEXT_MUTED}]"
            )
        return True

    if tokens and (stripped.startswith("/") or tokens[0] in _KNOWN_SUBCOMMANDS):
        if tokens[0] in _MODEL_AWARE_SUBCOMMANDS and "--model" not in tokens and "-m" not in tokens:
            tokens = [*tokens, "--model", active_state.model]
        try:
            app_runner(tokens)
        except (typer.Exit, SystemExit):
            pass
        except click.ClickException as exc:
            console.print(f"[red]{exc.format_message()}[/red]")
        return True

    _handle_question(
        console,
        stripped,
        model=active_state.model,
        conversation=active_state.conversation,
    )
    return True


def _build_prompt_session(history: CommandHistory) -> PromptSession[str]:
    """Create a cross-platform prompt_toolkit session with Tab completion and history."""
    style = PromptStyle.from_dict(
        {
            "prompt": f"bold {_ACCENT}",
            "completion-menu.completion": "bg:#262629 #e5e7eb",
            "completion-menu.completion.current": f"bg:{_ACCENT} #1c1c1e bold",
            "completion-menu.meta.completion": "bg:#262629 #9ca3af",
            "completion-menu.meta.completion.current": f"bg:{_ACCENT} #1c1c1e",
        }
    )
    return PromptSession(
        completer=OpenBagCompleter(),
        history=history,
        complete_while_typing=False,
        reserve_space_for_menu=6,
        style=style,
    )


def run_interactive_shell(
    console: Console,
    app: typer.Typer,
) -> None:
    """Launch the interactive OpenBag welcome screen and prompt loop."""
    state = InteractiveState(model=get_settings().ollama_model)
    render_welcome(console, model=state.model)

    def _invoke_cli(args: list[str]) -> None:
        app(args, prog_name="openbag", standalone_mode=False)

    use_tty_prompt = sys.stdin.isatty() and sys.stdout.isatty()
    session = _build_prompt_session(state.command_history) if use_tty_prompt else None

    while True:
        try:
            if session is not None:
                raw = session.prompt(HTML("  <prompt>❯</prompt> "))
            else:
                raw = console.input(f"  [bold {_ACCENT}]❯[/bold {_ACCENT}] ")
                state.command_history.store_string(raw)
        except (EOFError, KeyboardInterrupt):
            console.print(f"\n[{_TEXT_MUTED}]Goodbye.[/{_TEXT_MUTED}]")
            break

        should_continue = handle_interactive_input(raw, console, _invoke_cli, state=state)
        if not should_continue:
            console.print(f"[{_TEXT_MUTED}]Goodbye.[/{_TEXT_MUTED}]")
            break
