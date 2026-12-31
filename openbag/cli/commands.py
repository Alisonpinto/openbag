"""Typer CLI commands and Rich terminal output helpers."""

from __future__ import annotations

from collections import Counter
from enum import Enum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from openbag import __version__
from openbag.cli.setup import run_setup_wizard
from openbag.cli.streaming import render_streaming_answer
from openbag.config import DeveloperProfile, DifficultyLevel, get_settings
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
from openbag.intelligence import (
    ArchitectureReport,
    ContributionOpportunity,
    ContributionWorkflow,
    FileReference,
    IssueClassifier,
    IssueGuidance,
    OnboardingGuide,
    RepositoryAnalyzer,
    TechnologySummary,
    format_issue_guidance_markdown,
    format_markdown_report,
    format_onboarding_markdown,
)
from openbag.llm import LLMError, OllamaClient
from openbag.rag import IndexResult, RAGPipeline
from openbag.recommendations import RecommendationEngine
from openbag.repository import (
    CodeChunk,
    LoadedFile,
    chunk_repository,
    load_github_repository_files,
    load_local_repository_files,
)
from openbag.repository.loader import count_sensitive_exclusions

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
    sensitive_skipped = count_sensitive_exclusions([f.path for f in files])
    if sensitive_skipped > 0:
        table.add_row("Sensitive Files Excluded", str(sensitive_skipped))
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
    stream: Annotated[
        bool,
        typer.Option(
            "--stream/--no-stream",
            help="Stream response tokens progressively as Ollama generates them.",
        ),
    ] = True,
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
                f"Run [cyan]openbag analyze {repo}[/cyan] first.",
                title="No Index Found",
                border_style="yellow",
            )
        )
        return

    llm = OllamaClient(model=model)
    analyzer = RepositoryAnalyzer(pipeline=pipeline, llm=llm)
    if not stream:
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
        return

    refs, token_stream = analyzer.stream_ask_repository(repo_name, question, top_k=top_k)
    result = render_streaming_answer(
        console=console,
        token_stream=token_stream,
        title=f"OpenBag Answer ({llm.model})",
        border_style="green",
    )
    if result.error is not None and not result.text:
        _render_references(
            RepositoryAnalyzer.extract_references(matches),
            f"Retrieved Context — {repo_name}",
        )
    elif not result.interrupted:
        _render_references(refs, f"File References — {repo_name}")


class ArchitectureFormat(str, Enum):
    """Supported output formats for `openbag architecture`."""

    TERMINAL = "terminal"
    MARKDOWN = "markdown"
    MERMAID = "mermaid"


def _render_architecture_terminal(report: ArchitectureReport) -> None:
    """Render a full `ArchitectureReport` in the terminal with Rich."""
    console.print(
        Panel(
            Markdown(report.overview),
            title=f"Architecture — {report.repo_name}",
            border_style="cyan",
        )
    )
    console.print(Panel(report.directory_tree, title="Directory Tree", border_style="blue"))

    if report.technologies.frameworks or report.technologies.package_managers:
        fw = ", ".join(f.name for f in report.technologies.frameworks) or "None"
        pm = ", ".join(report.technologies.package_managers) or "None"
        console.print(f"[bold]Frameworks:[/bold] {fw}  |  [bold]Package Managers:[/bold] {pm}")

    if report.entry_points:
        ep_table = Table(title="Entry Points", show_header=True, header_style="bold cyan")
        ep_table.add_column("Target", style="bold")
        ep_table.add_column("Kind")
        ep_table.add_column("Confidence")
        ep_table.add_column("Evidence")
        for ep in report.entry_points:
            ep_table.add_row(ep.target, ep.kind, ep.confidence, ep.evidence)
        console.print(ep_table)

    if report.important_modules:
        mod_table = Table(title="Important Modules", show_header=True, header_style="bold cyan")
        mod_table.add_column("Module", style="bold")
        mod_table.add_column("Role")
        mod_table.add_column("Evidence")
        for mod in report.important_modules[:15]:
            mod_table.add_row(mod.path, mod.role, mod.reason)
        console.print(mod_table)

    if report.module_relationships:
        rel_table = Table(
            title=f"Module Relationships ({len(report.module_relationships)} total)",
            show_header=True,
            header_style="bold cyan",
        )
        rel_table.add_column("Source", style="bold")
        rel_table.add_column("Target")
        rel_table.add_column("Kind")
        for edge in report.module_relationships[:15]:
            rel_table.add_row(edge.source, edge.target, edge.kind)
        console.print(rel_table)

    if report.limitations:
        for lim in report.limitations:
            console.print(f"[yellow]Note:[/yellow] {lim}")


def architecture_command(
    target: Annotated[
        str,
        typer.Argument(help="Local repository path or GitHub repository URL."),
    ] = ".",
    depth: Annotated[
        int,
        typer.Option("--depth", "-d", min=1, max=10, help="Maximum directory tree depth."),
    ] = 3,
    output_format: Annotated[
        ArchitectureFormat,
        typer.Option("--format", "-f", help="Output format: terminal, markdown, or mermaid."),
    ] = ArchitectureFormat.TERMINAL,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write generated architecture output to a file."),
    ] = None,
    max_nodes: Annotated[
        int,
        typer.Option("--max-nodes", min=5, max=100, help="Maximum nodes in Mermaid diagram."),
    ] = 25,
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Override the configured Ollama model name."),
    ] = None,
    index: Annotated[
        bool,
        typer.Option("--index/--no-index", help="Index chunks and enrich overview with Ollama."),
    ] = False,
) -> None:
    """Generate a repository architecture map, entry points, and dependency diagram."""
    try:
        if _is_github_target(target):
            metadata = fetch_github_repository(target)
            raw_files = list_github_repository_files(target, ref=metadata.default_branch)
            loaded_files = load_github_repository_files(target, ref=metadata.default_branch)
        else:
            local_path = Path(target)
            if not local_path.exists():
                raise GitHubServiceError(
                    f"Target '{target}' is neither an existing local path "
                    "nor a valid GitHub repository URL."
                )
            metadata = load_local_git_repository(local_path)
            raw_files = list_local_git_files(local_path)
            loaded_files = load_local_repository_files(local_path)
    except GitHubServiceError as exc:
        _render_error("Repository Error", str(exc))
        raise typer.Exit(code=1) from exc

    all_paths = [f.path for f in raw_files]
    pipeline = RAGPipeline()
    if index and loaded_files:
        chunks = chunk_repository(loaded_files)
        if chunks:
            pipeline.index_repository(metadata.full_name, chunks)

    analyzer = RepositoryAnalyzer(pipeline=pipeline, llm=OllamaClient(model=model))
    report = analyzer.generate_architecture_report(
        repo_name=metadata.full_name,
        loaded_files=loaded_files,
        all_file_paths=all_paths,
        depth=depth,
        max_nodes=max_nodes,
        include_llm_overview=index,
    )

    if output_format == ArchitectureFormat.MARKDOWN:
        rendered = format_markdown_report(report)
    elif output_format == ArchitectureFormat.MERMAID:
        rendered = report.mermaid_diagram + "\n"
    else:
        rendered = format_markdown_report(report)

    if output is not None:
        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(rendered, encoding="utf-8")
            console.print(f"[green]Saved architecture output to {output}[/green]")
        except OSError as exc:
            _render_error("Output Error", f"Failed to write '{output}': {exc}")
            raise typer.Exit(code=1) from exc
        if output_format != ArchitectureFormat.TERMINAL:
            return

    if output_format == ArchitectureFormat.TERMINAL:
        _render_architecture_terminal(report)
    else:
        console.print(rendered)


def _render_technology_summary(summary: TechnologySummary) -> None:
    """Render a structured Rich report of detected technologies and dependencies."""
    overview = Table(
        title=f"Technology Summary — {summary.repo_name}",
        show_header=True,
        header_style="bold cyan",
    )
    overview.add_column("Category", style="bold")
    overview.add_column("Detected")

    langs = (
        ", ".join(f"{lang} ({count})" for lang, count in summary.languages.items())
        or "None detected"
    )
    overview.add_row("Languages", langs)
    overview.add_row(
        "Frameworks",
        ", ".join(fw.name for fw in summary.frameworks) or "None detected",
    )
    overview.add_row(
        "Package Managers",
        ", ".join(summary.package_managers) or "None detected",
    )
    overview.add_row(
        "Build Tools",
        ", ".join(summary.build_tools) or "None detected",
    )
    overview.add_row(
        "Dependency Files",
        ", ".join(summary.dependency_files) or "None found",
    )
    if summary.unsupported_files:
        overview.add_row("Unsupported Manifests", ", ".join(summary.unsupported_files))
    console.print(overview)

    if not summary.dependency_files and not summary.unsupported_files:
        console.print(
            Panel(
                "No supported dependency configuration files were found in this repository.",
                title="No Dependency Files",
                border_style="yellow",
            )
        )

    if summary.frameworks:
        fw_table = Table(title="Frameworks & Libraries", show_header=True, header_style="bold cyan")
        fw_table.add_column("Name", style="bold")
        fw_table.add_column("Ecosystem")
        fw_table.add_column("Confidence")
        fw_table.add_column("Source")
        fw_table.add_column("Evidence")
        for fw in summary.frameworks:
            fw_table.add_row(fw.name, fw.ecosystem, fw.confidence, fw.source, fw.evidence)
        console.print(fw_table)

    if summary.dependencies:
        dep_table = Table(title="Dependencies", show_header=True, header_style="bold cyan")
        dep_table.add_column("Name", style="bold")
        dep_table.add_column("Version")
        dep_table.add_column("Ecosystem")
        dep_table.add_column("Scope")
        dep_table.add_column("Source")
        for dep in summary.dependencies[:40]:
            dep_table.add_row(
                dep.name,
                dep.version or "-",
                dep.ecosystem,
                "dev" if dep.dev else "runtime",
                dep.source,
            )
        console.print(dep_table)
        if len(summary.dependencies) > 40:
            console.print(f"[dim]Showing 40 of {len(summary.dependencies)} dependencies.[/dim]")

    for warning in summary.warnings:
        console.print(f"[yellow]Warning:[/yellow] {warning}")


def technologies_command(
    target: Annotated[
        str,
        typer.Argument(help="Local repository path or GitHub repository URL."),
    ] = ".",
) -> None:
    """Detect languages, frameworks, dependencies, package managers, and build tools."""
    try:
        if _is_github_target(target):
            metadata = fetch_github_repository(target)
            raw_files = list_github_repository_files(target, ref=metadata.default_branch)
            loaded_files = load_github_repository_files(target, ref=metadata.default_branch)
        else:
            local_path = Path(target)
            if not local_path.exists():
                raise GitHubServiceError(
                    f"Target '{target}' is neither an existing local path "
                    "nor a valid GitHub repository URL."
                )
            metadata = load_local_git_repository(local_path)
            raw_files = list_local_git_files(local_path)
            loaded_files = load_local_repository_files(local_path)
    except GitHubServiceError as exc:
        _render_error("Repository Error", str(exc))
        raise typer.Exit(code=1) from exc

    all_paths = [f.path for f in raw_files]
    summary = RepositoryAnalyzer.analyze_technologies(
        repo_name=metadata.full_name,
        loaded_files=loaded_files,
        all_file_paths=all_paths,
    )
    _render_technology_summary(summary)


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
                f"Run [cyan]openbag analyze {repo}[/cyan] first.",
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
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Override the configured Ollama model name."),
    ] = None,
) -> None:
    """List and classify open GitHub issues for a repository."""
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

    classifier = IssueClassifier(llm=OllamaClient(model=model))
    analyses = classifier.classify_issues(slug, issues, level=level)
    if not analyses:
        level_label = level.value if level else "requested"
        console.print(
            Panel(
                f"No open issues matched difficulty [bold]{level_label}[/bold] for {slug}.",
                title="GitHub Issues",
            )
        )
        return

    table = Table(title=f"Classified Issues — {slug}", show_header=True, header_style="bold cyan")
    table.add_column("#", style="bold", width=6)
    table.add_column("Title")
    table.add_column("Difficulty")
    table.add_column("Complexity")
    table.add_column("Relevant Files")
    table.add_column("Labels")

    for item in analyses:
        labels = ", ".join(item.labels) if item.labels else "-"
        files = ", ".join(item.relevant_files[:3]) if item.relevant_files else "-"
        table.add_row(
            str(item.issue_number),
            item.title,
            item.difficulty.value.capitalize(),
            item.estimated_complexity,
            files,
            labels,
        )

    console.print(table)


def _render_issue_guidance_terminal(guidance: IssueGuidance, slug: str) -> None:
    """Render detailed issue guidance in the terminal with Rich."""
    summary_body = (
        f"[bold]{guidance.title}[/bold]\n\n"
        f"[bold cyan]State:[/bold cyan] {guidance.state}  |  "
        f"[bold cyan]Difficulty:[/bold cyan] {guidance.difficulty.value.capitalize()} "
        f"({guidance.estimated_complexity} complexity)\n"
        f"[bold cyan]URL:[/bold cyan] {guidance.url or 'N/A'}\n\n"
        f"[bold]Summary ({guidance.explanation.source}):[/bold]\n{guidance.explanation.summary}\n\n"
        f"[bold]Current behavior:[/bold] {guidance.explanation.current_behavior}\n"
        f"[bold]Expected behavior:[/bold] {guidance.explanation.expected_behavior}\n"
        f"[bold]Why it matters:[/bold] {guidance.explanation.why_it_matters}"
    )
    console.print(
        Panel(
            summary_body,
            title=f"Issue #{guidance.issue_number} — {slug}",
            border_style="cyan",
        )
    )

    if guidance.relevant_files:
        f_table = Table(title="Relevant Source Files", show_header=True, header_style="bold cyan")
        f_table.add_column("File", style="bold")
        f_table.add_column("Lines")
        f_table.add_column("Score", justify="right")
        f_table.add_column("Reason")
        for rf in guidance.relevant_files:
            f_table.add_row(rf.path, rf.line_range or "-", f"{rf.relevance_score:.2f}", rf.reason)
        console.print(f_table)

    if guidance.relevant_symbols:
        s_table = Table(
            title="Likely Functions & Classes", show_header=True, header_style="bold cyan"
        )
        s_table.add_column("Symbol", style="bold")
        s_table.add_column("Kind")
        s_table.add_column("Location")
        s_table.add_column("Reason")
        for sym in guidance.relevant_symbols:
            s_table.add_row(sym.name, sym.kind, f"{sym.file_path}:{sym.line_range}", sym.reason)
        console.print(s_table)

    if guidance.required_skills:
        sk_table = Table(
            title="Required & Helpful Skills", show_header=True, header_style="bold cyan"
        )
        sk_table.add_column("Skill", style="bold")
        sk_table.add_column("Level")
        sk_table.add_column("Reason")
        for sk in guidance.required_skills:
            sk_table.add_row(sk.name, sk.level, sk.reason)
        console.print(sk_table)

    if guidance.implementation_plan:
        plan_lines = "\n".join(
            f"{step.step_number}. {step.action}" + (f" (`{step.target}`)" if step.target else "")
            for step in guidance.implementation_plan
        )
        console.print(
            Panel(plan_lines, title="Suggested Implementation Plan", border_style="green")
        )

    if guidance.test_suggestions:
        t_table = Table(title="Suggested Tests", show_header=True, header_style="bold cyan")
        t_table.add_column("Category", style="bold")
        t_table.add_column("Target File")
        t_table.add_column("Status")
        t_table.add_column("Description")
        for ts in guidance.test_suggestions:
            status = "existing" if ts.is_existing_file else "proposed new"
            t_table.add_row(ts.category, ts.target_file, status, ts.description)
        console.print(t_table)

    if guidance.uncertainties:
        for note in guidance.uncertainties:
            console.print(f"[yellow]Note:[/yellow] {note}")


def explain_issue_command(
    issue_number: Annotated[
        int,
        typer.Argument(min=1, help="GitHub issue number to explain."),
    ],
    repo: Annotated[
        str,
        typer.Option("--repo", "-r", help="Local Git path, GitHub URL, or owner/repo slug."),
    ] = ".",
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Override the configured Ollama model name."),
    ] = None,
    output_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format: terminal or markdown."),
    ] = "terminal",
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write generated issue guidance to a file."),
    ] = None,
    ai: Annotated[
        bool,
        typer.Option("--ai/--no-ai", help="Use Ollama for explanation when available."),
    ] = True,
) -> None:
    """Analyse and explain a specific GitHub issue with grounded implementation guidance."""
    try:
        slug = _resolve_github_slug(repo)
        issue = fetch_issue_detail(slug, issue_number)
    except GitHubServiceError as exc:
        _render_error("Issue Retrieval Error", str(exc))
        raise typer.Exit(code=1) from exc

    loaded_files: list[LoadedFile] | None = None
    local_path = Path(repo)
    if local_path.exists() and not _is_github_target(repo):
        try:
            loaded_files = load_local_repository_files(local_path)
        except GitHubServiceError:
            loaded_files = None

    analyzer = RepositoryAnalyzer(llm=OllamaClient(model=model))
    guidance = analyzer.explain_issue_guidance(
        repo_name=slug,
        issue=issue,
        loaded_files=loaded_files,
        use_llm=ai,
    )

    rendered = format_issue_guidance_markdown(guidance)
    fmt_lower = output_format.strip().lower()
    if fmt_lower not in {"terminal", "markdown"}:
        _render_error(
            "Format Error",
            f"Unsupported format '{output_format}'. Use terminal or markdown.",
        )
        raise typer.Exit(code=1)

    if output is not None:
        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(rendered, encoding="utf-8")
            console.print(f"[green]Saved issue guidance to {output}[/green]")
        except OSError as exc:
            _render_error("Output Error", f"Failed to write '{output}': {exc}")
            raise typer.Exit(code=1) from exc
        if fmt_lower != "terminal":
            return

    if fmt_lower == "terminal":
        _render_issue_guidance_terminal(guidance, slug)
    else:
        console.print(rendered)


def recommend_command(
    repo: Annotated[
        str,
        typer.Option("--repo", "-r", help="Local Git path, GitHub URL, or owner/repo slug."),
    ] = ".",
    limit: Annotated[
        int,
        typer.Option("--limit", "-n", min=1, max=20, help="Maximum recommendations to display."),
    ] = 5,
    level: Annotated[
        DifficultyLevel | None,
        typer.Option("--level", "-l", help="Filter recommendations by difficulty."),
    ] = None,
    min_score: Annotated[
        float,
        typer.Option("--min-score", min=0.0, max=1.0, help="Minimum match score (0.0 to 1.0)."),
    ] = 0.0,
    language: Annotated[
        list[str] | None,
        typer.Option("--language", help="Override developer languages (repeatable)."),
    ] = None,
    experience: Annotated[
        DifficultyLevel | None,
        typer.Option("--experience", "-e", help="Override developer experience level."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Override the configured Ollama model name."),
    ] = None,
) -> None:
    """Recommend GitHub issues matched to your developer skill profile."""
    try:
        slug = _resolve_github_slug(repo)
        issues = fetch_open_issues(slug, limit=max(limit * 2, 10))
    except GitHubServiceError as exc:
        _render_error("Recommendation Error", str(exc))
        raise typer.Exit(code=1) from exc

    if not issues:
        console.print(
            Panel(f"No open issues found for [bold]{slug}[/bold].", title="Recommendations")
        )
        return

    base_profile = get_settings().developer_profile
    profile = DeveloperProfile(
        languages=language if language is not None else base_profile.languages,
        experience=experience or base_profile.experience,
        knowledge=base_profile.knowledge,
    )

    classifier = IssueClassifier(llm=OllamaClient(model=model))
    analyses = classifier.classify_issues(slug, issues)
    rec_result = RecommendationEngine(profile=profile).recommend_with_summary(
        analyses,
        profile=profile,
        level=level,
        min_score=min_score,
        limit=limit,
    )

    if not rec_result.recommendations:
        reason = rec_result.summary_message or f"No issues matched your filters for {slug}."
        console.print(
            Panel(
                f"{reason}\nTry adjusting `--level`, `--min-score`, or `--language`.",
                title="Recommendations",
                border_style="yellow",
            )
        )
        return

    console.print(
        f"[bold]Profile:[/bold] experience={profile.experience.value}, "
        f"languages={', '.join(profile.languages) or 'any'}, "
        f"knowledge={', '.join(profile.knowledge) or 'any'}"
    )
    for rec in rec_result.recommendations:
        matched = ", ".join(rec.matched_skills) or "General fit"
        missing = ", ".join(rec.missing_skills) or "None"
        files = ", ".join(rec.relevant_files[:4]) or "Not yet mapped"
        pos = (
            "; ".join(rec.explanation.positive_factors)
            if rec.explanation and rec.explanation.positive_factors
            else "None"
        )
        neg = (
            "; ".join(rec.explanation.negative_factors)
            if rec.explanation and rec.explanation.negative_factors
            else "None"
        )
        body = (
            f"[bold]{rec.title}[/bold]\n\n"
            f"[bold cyan]Match Score:[/bold cyan] {int(rec.match_score * 100)}%  |  "
            f"[bold cyan]Difficulty:[/bold cyan] {rec.difficulty.value.capitalize()} "
            f"({rec.estimated_complexity} complexity)\n"
            f"[bold cyan]Matched Skills:[/bold cyan] {matched}  |  "
            f"[bold cyan]Unfamiliar Skills:[/bold cyan] {missing}\n"
            f"[bold cyan]Relevant Files:[/bold cyan] {files}\n"
            f"[bold cyan]Positive Factors:[/bold cyan] {pos}\n"
            f"[bold cyan]Negative Factors:[/bold cyan] {neg}\n"
            f"[bold cyan]Why Suitable:[/bold cyan] {rec.why_suitable}\n"
            f"[bold cyan]Starting Point:[/bold cyan] {rec.suggested_starting_point}\n"
            f"[bold cyan]URL:[/bold cyan] {rec.url}"
        )
        console.print(Panel(body, title=f"Issue #{rec.issue_number}", border_style="green"))


class OnboardingFormat(str, Enum):
    """Supported output formats for `openbag onboard`."""

    TERMINAL = "terminal"
    MARKDOWN = "markdown"


def _render_onboarding_terminal(guide: OnboardingGuide) -> None:
    """Render a contributor onboarding guide in the terminal with Rich."""
    console.print(
        Panel(
            Markdown(guide.overview),
            title=f"Contributor Onboarding — {guide.repo_name}",
            border_style="cyan",
        )
    )
    console.print(Panel(guide.structure_summary, title="Project Structure", border_style="blue"))
    console.print(Panel(guide.directory_tree, title="Directory Tree", border_style="blue"))

    if guide.important_files:
        files_table = Table(title="Important Files", show_header=True, header_style="bold cyan")
        files_table.add_column("Priority", width=8)
        files_table.add_column("File", style="bold")
        files_table.add_column("Purpose")
        files_table.add_column("Why It Matters")
        for item in guide.important_files:
            files_table.add_row(f"P{item.priority}", item.path, item.purpose, item.why_it_matters)
        console.print(files_table)

    if guide.run_instructions:
        run_table = Table(
            title="How to Install and Run", show_header=True, header_style="bold cyan"
        )
        run_table.add_column("Category", style="bold")
        run_table.add_column("Command")
        run_table.add_column("Status")
        run_table.add_column("Source")
        for inst in guide.run_instructions:
            run_table.add_row(inst.category, inst.command, inst.status, inst.source)
        console.print(run_table)

    if guide.testing_instructions:
        test_table = Table(title="How to Run Tests", show_header=True, header_style="bold cyan")
        test_table.add_column("Framework", style="bold")
        test_table.add_column("Command")
        test_table.add_column("Status")
        test_table.add_column("Source")
        for test in guide.testing_instructions:
            test_table.add_row(test.framework, test.command, test.status, test.source)
        console.print(test_table)

    if guide.reading_order:
        read_table = Table(
            title="Recommended Reading Order", show_header=True, header_style="bold cyan"
        )
        read_table.add_column("#", width=4)
        read_table.add_column("File", style="bold")
        read_table.add_column("Reason")
        for rec in guide.reading_order:
            read_table.add_row(str(rec.order), rec.path, rec.reason)
        console.print(read_table)

    if guide.first_contribution_steps:
        steps_text = "\n".join(f"• {step}" for step in guide.first_contribution_steps)
        console.print(
            Panel(steps_text, title="Suggested First Contribution Steps", border_style="green")
        )

    if guide.limitations:
        for lim in guide.limitations:
            console.print(f"[yellow]Note:[/yellow] {lim}")


def onboard_command(
    target: Annotated[
        str,
        typer.Argument(help="Local repository path or GitHub repository URL."),
    ] = ".",
    output_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format: terminal or markdown."),
    ] = "terminal",
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write generated onboarding guide to a file."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Override the configured Ollama model name."),
    ] = None,
    ai: Annotated[
        bool,
        typer.Option("--ai/--no-ai", help="Optionally enrich overview using Ollama if running."),
    ] = False,
) -> None:
    """Generate a beginner-friendly contributor onboarding guide for a repository."""
    try:
        if _is_github_target(target):
            metadata = fetch_github_repository(target)
            raw_files = list_github_repository_files(target, ref=metadata.default_branch)
            loaded_files = load_github_repository_files(target, ref=metadata.default_branch)
        else:
            local_path = Path(target)
            if not local_path.exists():
                raise GitHubServiceError(
                    f"Target '{target}' is neither an existing local path "
                    "nor a valid GitHub repository URL."
                )
            metadata = load_local_git_repository(local_path)
            raw_files = list_local_git_files(local_path)
            loaded_files = load_local_repository_files(local_path)
    except GitHubServiceError as exc:
        _render_error("Repository Error", str(exc))
        raise typer.Exit(code=1) from exc

    all_paths = [f.path for f in raw_files]
    analyzer = RepositoryAnalyzer(llm=OllamaClient(model=model))
    guide = analyzer.generate_onboarding_guide(
        repo_name=metadata.full_name,
        loaded_files=loaded_files,
        all_file_paths=all_paths,
        use_llm=ai,
    )

    rendered = format_onboarding_markdown(guide)
    if output is not None:
        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(rendered, encoding="utf-8")
            console.print(f"[green]Saved onboarding guide to {output}[/green]")
        except OSError as exc:
            _render_error("Output Error", f"Failed to write '{output}': {exc}")
            raise typer.Exit(code=1) from exc
        if output_format != OnboardingFormat.TERMINAL:
            return

    if output_format == OnboardingFormat.TERMINAL:
        _render_onboarding_terminal(guide)
    else:
        console.print(rendered)


def _render_opportunities_table(opportunities: list[ContributionOpportunity]) -> None:
    table = Table(
        title="OpenBag Contribution Discovery",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("#", style="bold", width=4)
    table.add_column("Repository")
    table.add_column("Issue")
    table.add_column("Difficulty")
    table.add_column("Score", justify="right")
    table.add_column("Matched Skills")

    for idx, opp in enumerate(opportunities, start=1):
        skills = ", ".join(opp.matched_skills) or "General fit"
        table.add_row(
            str(idx),
            opp.repo_slug,
            f"#{opp.issue_number} {opp.title}",
            opp.difficulty.value.capitalize(),
            f"{int(opp.match_score * 100)}%",
            skills,
        )
    console.print(table)


def _explore_opportunities_interactively(
    workflow: ContributionWorkflow,
    opportunities: list[ContributionOpportunity],
    repo_paths: dict[str, Path | None],
    use_llm: bool,
) -> None:
    """Allow interactive selection and exploration of ranked contribution opportunities."""
    while True:
        try:
            choice = console.input(
                "\n[bold cyan]Select an issue to explore (1-"
                f"{len(opportunities)}, or 'q' to quit):[/bold cyan] "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            console.print("[dim]Exiting contribution discovery.[/dim]")
            return

        if choice.lower() in {"q", "quit", "exit", ""}:
            return
        if not choice.isdigit() or not (1 <= int(choice) <= len(opportunities)):
            console.print(
                f"[yellow]Invalid selection '{choice}'. "
                f"Enter 1-{len(opportunities)} or 'q'.[/yellow]"
            )
            continue

        selected = opportunities[int(choice) - 1]
        local_path = repo_paths.get(selected.repo_slug.lower())
        try:
            guidance = workflow.explain_opportunity(
                selected,
                local_path=local_path,
                use_llm=use_llm,
            )
        except GitHubServiceError as exc:
            _render_error("Issue Retrieval Error", str(exc))
            continue

        _render_issue_guidance_terminal(guidance, selected.repo_slug)

        while True:
            try:
                action = (
                    console.input(
                        "\n[dim]Actions: [d]etails  [f]iles  [p]lan  "
                        "[t]ests  [b]ack  [q]uit:[/dim] "
                    )
                    .strip()
                    .lower()
                )
            except (EOFError, KeyboardInterrupt):
                return

            if action in {"q", "quit"}:
                return
            if action in {"b", "back", ""}:
                _render_opportunities_table(opportunities)
                break
            if action in {"d", "details"}:
                _render_issue_guidance_terminal(guidance, selected.repo_slug)
            elif action in {"f", "files"}:
                if guidance.relevant_files:
                    for rf in guidance.relevant_files:
                        console.print(f"  • [bold]{rf.path}[/bold] — {rf.reason}")
                else:
                    console.print("[yellow]No relevant files identified.[/yellow]")
            elif action in {"p", "plan"}:
                for step in guidance.implementation_plan:
                    tgt = f" (`{step.target}`)" if step.target else ""
                    console.print(f"  {step.step_number}. {step.action}{tgt}")
            elif action in {"t", "tests"}:
                for ts in guidance.test_suggestions:
                    console.print(f"  • [{ts.category}] {ts.target_file}: {ts.description}")
            else:
                console.print("[yellow]Unknown action. Use d, f, p, t, b, or q.[/yellow]")


def start_contributing_command(
    limit: Annotated[
        int,
        typer.Option("--limit", "-n", min=1, max=20, help="Maximum recommendations to display."),
    ] = 5,
    level: Annotated[
        DifficultyLevel | None,
        typer.Option("--level", "-l", help="Filter issues by estimated difficulty."),
    ] = None,
    language: Annotated[
        list[str] | None,
        typer.Option("--language", help="Filter or override developer languages (repeatable)."),
    ] = None,
    experience: Annotated[
        DifficultyLevel | None,
        typer.Option("--experience", "-e", help="Override developer experience level."),
    ] = None,
    repo: Annotated[
        list[str] | None,
        typer.Option("--repo", "-r", help="Target local path or GitHub repo (repeatable)."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Override the configured Ollama model name."),
    ] = None,
    ai: Annotated[
        bool,
        typer.Option("--ai/--no-ai", help="Use Ollama for classification and issue guidance."),
    ] = True,
    interactive: Annotated[
        bool,
        typer.Option(
            "--interactive/--non-interactive",
            help="Prompt to explore individual recommendations interactively.",
        ),
    ] = True,
) -> None:
    """Discover suitable repositories and open issues matched to your skills."""
    workflow = ContributionWorkflow(llm=OllamaClient(model=model))
    result = workflow.run(
        repo_targets=repo,
        languages=language,
        experience=experience,
        level=level,
        limit=limit,
        use_llm=ai,
    )

    ps = result.profile_summary
    console.print(
        Panel(
            f"[bold]Experience:[/bold] {ps.experience.value}  |  "
            f"[bold]Languages:[/bold] {', '.join(ps.languages) or 'Not configured'}  |  "
            f"[bold]Knowledge:[/bold] {', '.join(ps.knowledge) or 'Not configured'}",
            title="Developer Profile",
            border_style="cyan",
        )
    )

    for warn in result.warnings:
        console.print(f"[yellow]Note:[/yellow] {warn}")

    if not result.opportunities:
        console.print(
            Panel(
                "No matching open contribution opportunities were found.\n"
                "Try specifying `--repo owner/repo` or broadening `--level` / `--language`.",
                title="No Opportunities Found",
                border_style="yellow",
            )
        )
        return

    _render_opportunities_table(result.opportunities)
    console.print(
        "[dim]Note: Match scores are heuristic estimates, not guarantees of suitability.[/dim]"
    )

    if interactive:
        repo_paths = {cand.slug.lower(): cand.local_path for cand in result.repositories}
        _explore_opportunities_interactively(workflow, result.opportunities, repo_paths, ai)


def setup_command(
    check: Annotated[
        bool,
        typer.Option(
            "--check",
            help="Inspect environment and dependencies without changing configuration.",
        ),
    ] = False,
    non_interactive: Annotated[
        bool,
        typer.Option(
            "--non-interactive",
            help="Run environment checks and report status without prompting.",
        ),
    ] = False,
    advanced: Annotated[
        bool,
        typer.Option(
            "--advanced",
            help=(
                "Show all setup prompts including experience, skills, Ollama endpoint, "
                "embedding model, and GitHub token."
            ),
        ),
    ] = False,
) -> None:
    """Run the guided first-time setup wizard or check environment readiness."""
    ok = run_setup_wizard(
        console=console,
        check_only=check,
        non_interactive=non_interactive,
        advanced=advanced,
    )
    if not ok:
        raise typer.Exit(code=1)


def register_commands(app: typer.Typer) -> None:
    """Register all OpenBag subcommands on the root Typer application."""
    app.command(name="version")(version_command)
    app.command(name="config")(config_command)
    app.command(name="setup")(setup_command)
    app.command(name="analyze")(analyse_command)
    app.command(name="analyse", hidden=True)(analyse_command)
    app.command(name="architecture")(architecture_command)
    app.command(name="technologies")(technologies_command)
    app.command(name="onboard")(onboard_command)
    app.command(name="start-contributing")(start_contributing_command)
    app.command(name="ask")(ask_command)
    app.command(name="explain-symbol")(explain_symbol_command)
    app.command(name="issues")(issues_command)
    app.command(name="explain-issue")(explain_issue_command)
    app.command(name="recommend")(recommend_command)
