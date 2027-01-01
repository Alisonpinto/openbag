"""Entrypoint for the OpenBag CLI application."""

from __future__ import annotations

from typing import Annotated

import typer

from openbag import __version__
from openbag.cli import register_commands
from openbag.cli.commands import console
from openbag.cli.interactive import run_interactive_shell

app = typer.Typer(
    name="openbag",
    help="AI-powered CLI assistant for understanding open-source repositories.",
    no_args_is_help=False,
    rich_markup_mode="rich",
    context_settings={"help_option_names": ["-h", "--help"]},
)


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"[bold cyan]openbag[/bold cyan] v{__version__}")
        raise typer.Exit()


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-v",
            callback=_version_callback,
            is_eager=True,
            help="Show the OpenBag version and exit.",
        ),
    ] = False,
) -> None:
    """OpenBag CLI root callback."""
    if ctx.invoked_subcommand is None:
        run_interactive_shell(console, app)


register_commands(app)
