"""Claude Code-inspired interactive welcome experience and REPL for OpenBag."""

from __future__ import annotations

import shlex
from collections.abc import Callable
from pathlib import Path

import click
import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from openbag import __version__
from openbag.config import get_settings
from openbag.github import GitHubServiceError, load_local_git_repository
from openbag.intelligence import RepositoryAnalyzer
from openbag.llm import LLMError, OllamaClient
from openbag.rag import RAGPipeline

# Charcoal dark surface palette
_BG_SURFACE = "on #1c1c1e"
_BORDER_MUTED = "#3a3a3f"
_ACCENT = "#d97757"
_TEXT_PRIMARY = "#e5e7eb"
_TEXT_MUTED = "#9ca3af"

_KNOWN_SUBCOMMANDS = frozenset(
    {
        "version",
        "config",
        "analyse",
        "architecture",
        "ask",
        "explain-symbol",
        "issues",
        "explain-issue",
        "recommend",
    }
)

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
) -> None:
    """Render the compact, responsive Claude Code-inspired welcome interface."""
    settings = get_settings()
    if ollama_available is None:
        ollama_available, model_name = _check_ollama_status(
            settings.ollama_base_url,
            settings.ollama_model,
        )
    else:
        model_name = settings.ollama_model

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
            f"[bold]ollama serve[/bold] for AI answers.[/{_TEXT_MUTED}]"
        )
    console.print(Rule(style=_BORDER_MUTED), width=width)
    console.print(
        f"  [bold {_ACCENT}]❯[/bold {_ACCENT}] "
        f"[{_TEXT_MUTED}]Type your question or command...[/{_TEXT_MUTED}]"
    )
    console.print(Rule(style=_BORDER_MUTED), width=width)

    shortcuts = (
        "Enter submit · /help commands · /analyse index · /issues · /clear redraw · Ctrl+C exit"
        if width >= 78
        else "/help commands · /analyse · /clear · Ctrl+C exit"
    )
    console.print(f"  [{_TEXT_MUTED}]{shortcuts}[/{_TEXT_MUTED}]")
    console.print()


def _render_interactive_help(console: Console) -> None:
    """Display available interactive slash commands and repository Q&A usage."""
    table = Table(show_header=True, header_style=f"bold {_ACCENT}", border_style=_BORDER_MUTED)
    table.add_column("Input", style=f"bold {_TEXT_PRIMARY}")
    table.add_column("Action", style=_TEXT_MUTED)
    table.add_row("<question>", "Ask a natural-language question about the current repository")
    table.add_row("/analyse [target]", "Analyse and index a local path or GitHub URL")
    table.add_row("/architecture [target]", "Summarize repository architecture and modules")
    table.add_row("/issues [--level ...]", "List and classify open GitHub issues")
    table.add_row("/explain-issue <num>", "Explain a specific GitHub issue")
    table.add_row("/recommend", "Get personalised issue recommendations")
    table.add_row("/config", "Show active OpenBag configuration")
    table.add_row("/clear", "Clear and redraw the welcome header")
    table.add_row("/exit", "Exit OpenBag")
    console.print(table)


def _handle_question(console: Console, question: str) -> None:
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
    matches = pipeline.retrieve_context(repo_name, question)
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

    llm = OllamaClient()
    analyzer = RepositoryAnalyzer(pipeline=pipeline, llm=llm)
    try:
        answer = analyzer.ask_repository(repo_name, question)
        console.print(
            Panel(
                Markdown(answer.answer),
                title=f"OpenBag ({llm.model})",
                border_style=_ACCENT,
                style=_BG_SURFACE,
            )
        )
    except LLMError as exc:
        console.print(
            Panel(
                f"{exc}\n\nShowing matching repository locations instead:",
                title="Ollama Unavailable",
                border_style="yellow",
                style=_BG_SURFACE,
            )
        )
        refs = RepositoryAnalyzer.extract_references(matches)
        for ref in refs:
            console.print(f"  • [bold]{ref.format_location()}[/bold]")


def handle_interactive_input(
    raw_input: str,
    console: Console,
    app_runner: Callable[[list[str]], None],
) -> bool:
    """Process one line of interactive input. Returns False when the session should exit."""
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
        console.clear()
        render_welcome(console)
        return True

    # Support slash-prefixed commands or direct subcommand names
    command_text = stripped[1:] if stripped.startswith("/") else stripped
    try:
        tokens = shlex.split(command_text)
    except ValueError as exc:
        console.print(f"[red]Invalid command syntax:[/red] {exc}")
        return True

    if tokens and (stripped.startswith("/") or tokens[0] in _KNOWN_SUBCOMMANDS):
        try:
            app_runner(tokens)
        except (typer.Exit, SystemExit):
            pass
        except click.ClickException as exc:
            console.print(f"[red]{exc.format_message()}[/red]")
        return True

    _handle_question(console, stripped)
    return True


def run_interactive_shell(
    console: Console,
    app: typer.Typer,
) -> None:
    """Launch the interactive OpenBag welcome screen and prompt loop."""
    render_welcome(console)

    def _invoke_cli(args: list[str]) -> None:
        app(args, prog_name="openbag", standalone_mode=False)

    while True:
        try:
            raw = console.input(f"  [bold {_ACCENT}]❯[/bold {_ACCENT}] ")
        except (EOFError, KeyboardInterrupt):
            console.print(f"\n[{_TEXT_MUTED}]Goodbye.[/{_TEXT_MUTED}]")
            break

        should_continue = handle_interactive_input(raw, console, _invoke_cli)
        if not should_continue:
            console.print(f"[{_TEXT_MUTED}]Goodbye.[/{_TEXT_MUTED}]")
            break
