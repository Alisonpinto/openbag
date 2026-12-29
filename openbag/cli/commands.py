"""Typer CLI commands and Rich terminal output helpers."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from openbag import __version__
from openbag.config import DifficultyLevel, get_settings
from openbag.github import (
    GitHubServiceError,
    RepositoryFile,
    RepositoryMetadata,
    fetch_github_repository,
    fetch_issue_detail,
    fetch_open_issues,
    list_github_repository_files,
    list_local_git_files,
    load_local_git_repository,
    parse_github_repo_url,
)
from openbag.intelligence import FileReference, RepositoryAnalyzer
from openbag.llm import LLMError, OllamaClient
from openbag.rag import IndexResult, RAGPipeline
from openbag.repository import (
    CodeChunk,
    LoadedFile,
    chunk_repository,
    load_github_repository_files,
    load_local_repository_files,
)

console = Console()


def render_phase_notice(feature: str, phase: str, detail: str | None = None) -> None:
    """Display a consistent Rich status panel for commands implemented in later phases."""
    body = f"[bold]{feature}[/bold] is scheduled for [cyan]{phase}[/cyan]."
    if detail:
        body = f"{body}\n{detail}"
    console.print(Panel(body, title="OpenBag Roadmap", border_style="yellow"))


def _render_error(title: str, message: str) -> None:
    console.print(Panel(message, title=title, border_style="red"))


def _is_github_target(target: str) -> bool:
    """Return True if target looks like a GitHub URL or `owner/repo` slug."""
    if Path(target).exists():
        return False
    try:
        parse_github_repo_url(target)
        return True
    except GitHubServiceError:
        return False


def _resolve_github_slug(repo_target: str) -> str:
    """Resolve a GitHub `owner/repo` slug from a URL, slug, or local Git repository."""
    if _is_github_target(repo_target):
        return parse_github_repo_url(repo_target)

    local_path = Path(repo_target)
    if not local_path.exists():
        raise GitHubServiceError(
            f"Target '{repo_target}' is neither an existing local path nor a valid GitHub URL."
        )

    metadata = load_local_git_repository(local_path)
    if not metadata.github_slug:
        raise GitHubServiceError(
            f"Local repository '{local_path.resolve()}' does not have a GitHub remote."
        )
    return metadata.github_slug


def _render_repository_summary(
    metadata: RepositoryMetadata,
    files: list[RepositoryFile],
    loaded_files: list[LoadedFile],
    chunks: list[CodeChunk],
    index_result: IndexResult | None = None,
) -> None:
    """Render a Rich summary table for a GitHub or local Git repository."""
    table = Table(
        title=f"Repository: {metadata.full_name}",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Property", style="bold")
    table.add_column("Value")

    source_kind = "Local Git" if metadata.is_local else "GitHub"
    table.add_row("Source", source_kind)
    table.add_row("Default Branch", metadata.default_branch)
    if metadata.description:
        table.add_row("Description", metadata.description)
    if metadata.language:
        table.add_row("Primary Language", metadata.language)
    if not metadata.is_local:
        table.add_row("Stars", str(metadata.stars))
        table.add_row("Open Issues (GitHub count)", str(metadata.open_issues_count))
    if metadata.url:
        table.add_row("URL / Remote", metadata.url)
    table.add_row("Files Discovered", str(len(files)))
    table.add_row("Files Processed", str(len(loaded_files)))
    table.add_row("Chunks Generated", str(len(chunks)))
    if index_result is not None:
        table.add_row(
            "Vector Index",
            f"{index_result.chunks_indexed} chunks in '{index_result.collection_name}'",
        )

    lang_counts = Counter(f.language for f in loaded_files if f.language != "unknown")
    if lang_counts:
        lang_summary = ", ".join(f"{lang} ({count})" for lang, count in lang_counts.most_common(6))
        table.add_row("Languages Detected", lang_summary)

    sample_paths = ", ".join(f.path for f in loaded_files[:5] or files[:5])
    if sample_paths:
        suffix = " ..." if len(loaded_files or files) > 5 else ""
        table.add_row("Sample Files", f"{sample_paths}{suffix}")

    console.print(table)


def _render_references(references: list[FileReference], title: str) -> None:
    """Render a Rich table of file and line-range references."""
    if not references:
        return
    table = Table(title=title, show_header=True, header_style="bold cyan")
    table.add_column("Location", style="bold")
    table.add_column("Symbol")
    table.add_column("Kind")

    for ref in references:
        table.add_row(
            ref.format_location(),
            ref.symbol_name or "-",
            ref.symbol_kind or "-",
        )

    console.print(table)


def version_command() -> None:
    """Show the installed OpenBag version."""
    console.print(f"[bold cyan]openbag[/bold cyan] v{__version__}")


def config_command() -> None:
    """Display the active OpenBag configuration (secrets masked)."""
    settings = get_settings()
    table = Table(title="OpenBag Configuration", show_header=True, header_style="bold cyan")
    table.add_column("Setting", style="bold")
    table.add_column("Value")

    for key, value in settings.masked_summary().items():
        table.add_row(key, value)

    console.print(table)


def analyse_command(
    target: Annotated[
        str,
        typer.Argument(help="Local repository path or GitHub repository URL."),
    ],
    index: Annotated[
        bool,
        typer.Option(
            "--index/--no-index",
            help="Generate embeddings and store chunks in ChromaDB.",
        ),
    ] = True,
) -> None:
    """Analyse a local Git repository or GitHub repository URL."""
    try:
        if _is_github_target(target):
            metadata = fetch_github_repository(target)
            files = list_github_repository_files(target, ref=metadata.default_branch)
            loaded_files = load_github_repository_files(target, ref=metadata.default_branch)
        else:
            local_path = Path(target)
            if not local_path.exists():
                raise GitHubServiceError(
                    f"Target '{target}' is neither an existing local path "
                    "nor a valid GitHub repository URL."
                )
            metadata = load_local_git_repository(local_path)
            files = list_local_git_files(local_path)
            loaded_files = load_local_repository_files(local_path)
    except GitHubServiceError as exc:
        _render_error("Repository Error", str(exc))
        raise typer.Exit(code=1) from exc

    chunks = chunk_repository(loaded_files)
    index_result: IndexResult | None = None
    if index and chunks:
        index_result = RAGPipeline().index_repository(metadata.full_name, chunks)

    _render_repository_summary(metadata, files, loaded_files, chunks, index_result)
    if index_result is not None:
        console.print(
            f"[green]Indexed {index_result.chunks_indexed} chunks.[/green] "
            'Ask questions with [cyan]openbag ask "..."[/cyan].'
        )


def _resolve_repo_name(repo_target: str) -> str:
    """Resolve the repository identifier used as the ChromaDB collection key."""
    if _is_github_target(repo_target):
        return parse_github_repo_url(repo_target)
    local_path = Path(repo_target)
    if not local_path.exists():
        raise GitHubServiceError(
            f"Target '{repo_target}' is neither an existing local path nor a valid GitHub URL."
        )
    return load_local_git_repository(local_path).full_name


def ask_command(
    question: Annotated[
        str,
        typer.Argument(help="Natural-language question about the analysed codebase."),
    ],
    repo: Annotated[
        str,
        typer.Option("--repo", "-r", help="Local Git path, GitHub URL, or owner/repo slug."),
    ] = ".",
    top_k: Annotated[
        int,
        typer.Option("--top-k", "-k", min=1, max=20, help="Number of code chunks to retrieve."),
    ] = 5,
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Override the configured Ollama model name."),
    ] = None,
) -> None:
    """Ask a natural-language question about the analysed repository."""
    try:
        repo_name = _resolve_repo_name(repo)
    except GitHubServiceError as exc:
        _render_error("Repository Error", str(exc))
        raise typer.Exit(code=1) from exc

    pipeline = RAGPipeline()
    matches = pipeline.retrieve_context(repo_name, question, top_k=top_k)
    if not matches:
        console.print(
            Panel(
                f"No indexed chunks found for [bold]{repo_name}[/bold].\n"
                f"Run [cyan]openbag analyse {repo}[/cyan] first.",
                title="No Index Found",
                border_style="yellow",
            )
        )
        return

    llm = OllamaClient(model=model)
    analyzer = RepositoryAnalyzer(pipeline=pipeline, llm=llm)
    try:
        repo_answer = analyzer.ask_repository(repo_name, question, top_k=top_k)
        console.print(
            Panel(
                Markdown(repo_answer.answer),
                title=f"OpenBag Answer ({llm.model})",
                border_style="green",
            )
        )
        _render_references(repo_answer.references, f"File References — {repo_name}")
    except LLMError as exc:
        _render_error("LLM Inference Error", str(exc))
        _render_references(
            RepositoryAnalyzer.extract_references(matches),
            f"Retrieved Context — {repo_name}",
        )


def architecture_command(
    target: Annotated[
        str,
        typer.Argument(help="Local repository path or GitHub repository URL."),
    ] = ".",
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Override the configured Ollama model name."),
    ] = None,
    index: Annotated[
        bool,
        typer.Option("--index/--no-index", help="Index chunks before generating overview."),
    ] = True,
) -> None:
    """Explain the architecture, directories, and key modules of a repository."""
    try:
        if _is_github_target(target):
            metadata = fetch_github_repository(target)
            loaded_files = load_github_repository_files(target, ref=metadata.default_branch)
        else:
            local_path = Path(target)
            if not local_path.exists():
                raise GitHubServiceError(
                    f"Target '{target}' is neither an existing local path "
                    "nor a valid GitHub repository URL."
                )
            metadata = load_local_git_repository(local_path)
            loaded_files = load_local_repository_files(local_path)
    except GitHubServiceError as exc:
        _render_error("Repository Error", str(exc))
        raise typer.Exit(code=1) from exc

    chunks = chunk_repository(loaded_files)
    pipeline = RAGPipeline()
    if index and chunks:
        pipeline.index_repository(metadata.full_name, chunks)

    analyzer = RepositoryAnalyzer(pipeline=pipeline, llm=OllamaClient(model=model))
    summary = analyzer.explain_architecture(metadata.full_name, loaded_files, chunks)

    console.print(
        Panel(
            Markdown(summary.overview),
            title=f"Architecture — {summary.repo_name}",
            border_style="cyan",
        )
    )
    if summary.top_directories:
        console.print(f"[bold]Top Directories:[/bold] {', '.join(summary.top_directories)}")
    if summary.key_symbols:
        console.print(f"[bold]Key Symbols:[/bold] {', '.join(summary.key_symbols[:8])}")
    _render_references(summary.references, f"Referenced Files — {summary.repo_name}")


def explain_symbol_command(
    symbol_name: Annotated[
        str,
        typer.Argument(help="Function or class name to explain."),
    ],
    repo: Annotated[
        str,
        typer.Option("--repo", "-r", help="Local Git path, GitHub URL, or owner/repo slug."),
    ] = ".",
    top_k: Annotated[
        int,
        typer.Option("--top-k", "-k", min=1, max=20, help="Number of code chunks to retrieve."),
    ] = 5,
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Override the configured Ollama model name."),
    ] = None,
) -> None:
    """Explain a specific function or class in the analysed repository."""
    try:
        repo_name = _resolve_repo_name(repo)
    except GitHubServiceError as exc:
        _render_error("Repository Error", str(exc))
        raise typer.Exit(code=1) from exc

    pipeline = RAGPipeline()
    matches = pipeline.retrieve_context(repo_name, symbol_name, top_k=top_k)
    if not matches:
        console.print(
            Panel(
                f"No indexed chunks found for [bold]{repo_name}[/bold].\n"
                f"Run [cyan]openbag analyse {repo}[/cyan] first.",
                title="No Index Found",
                border_style="yellow",
            )
        )
        return

    llm = OllamaClient(model=model)
    analyzer = RepositoryAnalyzer(pipeline=pipeline, llm=llm)
    try:
        result = analyzer.explain_symbol(repo_name, symbol_name, top_k=top_k)
        console.print(
            Panel(
                Markdown(result.answer),
                title=f"Symbol: {symbol_name} ({llm.model})",
                border_style="green",
            )
        )
        _render_references(result.references, f"File References — {symbol_name}")
    except LLMError as exc:
        _render_error("LLM Inference Error", str(exc))
        _render_references(
            RepositoryAnalyzer.extract_references(matches),
            f"Matching Locations — {symbol_name}",
        )


def issues_command(
    repo: Annotated[
        str,
        typer.Option("--repo", "-r", help="Local Git path, GitHub URL, or owner/repo slug."),
    ] = ".",
    limit: Annotated[
        int,
        typer.Option(
            "--limit",
            "-n",
            min=1,
            max=50,
            help="Maximum number of open issues to fetch.",
        ),
    ] = 10,
    level: Annotated[
        DifficultyLevel | None,
        typer.Option("--level", "-l", help="Filter issues by estimated difficulty."),
    ] = None,
) -> None:
    """List open GitHub issues for a repository."""
    try:
        slug = _resolve_github_slug(repo)
        issues = fetch_open_issues(slug, limit=limit)
    except GitHubServiceError as exc:
        _render_error("Issue Retrieval Error", str(exc))
        raise typer.Exit(code=1) from exc

    if not issues:
        console.print(
            Panel(f"No open issues found for [bold]{slug}[/bold].", title="GitHub Issues")
        )
        return

    table = Table(title=f"Open Issues — {slug}", show_header=True, header_style="bold cyan")
    table.add_column("#", style="bold", width=6)
    table.add_column("Title")
    table.add_column("Labels")
    table.add_column("Comments", justify="right")

    for issue in issues:
        labels = ", ".join(issue.labels) if issue.labels else "-"
        table.add_row(str(issue.number), issue.title, labels, str(issue.comments_count))

    console.print(table)
    if level is not None:
        render_phase_notice(
            f"AI difficulty filtering (--level {level.value})",
            "Phase 7",
            "Showing unfiltered open issues until Phase 7 issue classification is implemented.",
        )


def explain_issue_command(
    issue_number: Annotated[
        int,
        typer.Argument(min=1, help="GitHub issue number to explain."),
    ],
    repo: Annotated[
        str,
        typer.Option("--repo", "-r", help="Local Git path, GitHub URL, or owner/repo slug."),
    ] = ".",
) -> None:
    """Fetch and display details for a specific GitHub issue."""
    try:
        slug = _resolve_github_slug(repo)
        issue = fetch_issue_detail(slug, issue_number)
    except GitHubServiceError as exc:
        _render_error("Issue Retrieval Error", str(exc))
        raise typer.Exit(code=1) from exc

    labels = ", ".join(issue.labels) if issue.labels else "None"
    excerpt = (
        (issue.body[:400] + "...") if len(issue.body) > 400 else (issue.body or "No description.")
    )
    body = (
        f"[bold]{issue.title}[/bold]\n"
        f"[dim]State:[/dim] {issue.state}  |  [dim]Author:[/dim] {issue.author or 'unknown'}  |  "
        f"[dim]Comments:[/dim] {issue.comments_count}\n"
        f"[dim]Labels:[/dim] {labels}\n"
        f"[dim]URL:[/dim] {issue.url}\n\n"
        f"{excerpt}"
    )
    console.print(Panel(body, title=f"{slug} #{issue.number}", border_style="cyan"))
    render_phase_notice(
        "AI issue difficulty & code-context analysis",
        "Phase 7",
        "Automated complexity estimation and file suggestions will be added in Phase 7.",
    )


def recommend_command() -> None:
    """Recommend GitHub issues matched to your developer skill profile."""
    render_phase_notice(
        "Personalised issue recommendations",
        "Phase 8",
        "Skill-profile matching and recommendation ranking are not yet enabled.",
    )


def register_commands(app: typer.Typer) -> None:
    """Register all OpenBag subcommands on the root Typer application."""
    app.command(name="version")(version_command)
    app.command(name="config")(config_command)
    app.command(name="analyse")(analyse_command)
    app.command(name="architecture")(architecture_command)
    app.command(name="ask")(ask_command)
    app.command(name="explain-symbol")(explain_symbol_command)
    app.command(name="issues")(issues_command)
    app.command(name="explain-issue")(explain_issue_command)
    app.command(name="recommend")(recommend_command)
