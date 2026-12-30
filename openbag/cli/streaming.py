"""Shared Rich Live streaming display and Ctrl+C interruption handling."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel

from openbag.llm import LLMError


@dataclass
class StreamResult:
    """Outcome of consuming a streaming LLM response."""

    text: str
    interrupted: bool = False
    error: LLMError | None = None


def render_streaming_answer(
    console: Console,
    token_stream: Iterator[str],
    title: str,
    border_style: str = "green",
    panel_style: str = "",
) -> StreamResult:
    """Render an incremental token stream inside a single Rich Live Markdown panel."""
    chunks: list[str] = []
    interrupted = False
    stream_error: LLMError | None = None

    with Live(
        Panel("", title=title, border_style=border_style, style=panel_style),
        console=console,
        refresh_per_second=12,
    ) as live:
        try:
            for token in token_stream:
                chunks.append(token)
                live.update(
                    Panel(
                        Markdown("".join(chunks)),
                        title=title,
                        border_style=border_style,
                        style=panel_style,
                    )
                )
        except KeyboardInterrupt:
            interrupted = True
        except LLMError as exc:
            stream_error = exc
        finally:
            close_fn = getattr(token_stream, "close", None)
            if callable(close_fn):
                close_fn()

    text = "".join(chunks)
    if interrupted:
        console.print("[yellow]Generation interrupted.[/yellow]")
    elif stream_error is not None:
        if text:
            console.print(
                Panel(
                    f"{stream_error}\n\n[dim]Partial response preserved above.[/dim]",
                    title="Stream Interrupted",
                    border_style="yellow",
                    style=panel_style,
                )
            )
        else:
            console.print(
                Panel(
                    str(stream_error),
                    title="LLM Inference Error",
                    border_style="red",
                    style=panel_style,
                )
            )

    return StreamResult(text=text, interrupted=interrupted, error=stream_error)
