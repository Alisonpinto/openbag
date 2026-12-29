"""Entrypoint for the OpenBag CLI application."""

from __future__ import annotations

from typing import Annotated

import typer

from openbag import __version__
from openbag.cli import register_commands
from openbag.cli.commands import console

app = typer.Typer(
    name="openbag",
    help="AI-powered CLI assistant for understanding open-source repositories.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"[bold cyan]openbag[/bold cyan] v{__version__}")
        raise typer.Exit()


@app.callback()
def main(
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


register_commands(app)
