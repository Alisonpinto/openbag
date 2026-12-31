"""Interactive first-time setup wizard and environment diagnostics for OpenBag."""

from __future__ import annotations

import getpass
import importlib.util
import json
import os
import shutil
import sys
from collections.abc import Callable
from enum import Enum
from pathlib import Path

import httpx
import typer
from github import Auth, Github, GithubException
from pydantic import BaseModel, Field
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from openbag.config import (
    DifficultyLevel,
    OpenBagSettings,
    get_settings,
    get_user_config_path,
    save_user_config,
)
from openbag.llm import LLMError, OllamaClient

_REQUIRED_PACKAGES: tuple[tuple[str, str], ...] = (
    ("typer", "typer"),
    ("rich", "rich"),
    ("pydantic", "pydantic"),
    ("pydantic_settings", "pydantic-settings"),
    ("httpx", "httpx"),
    ("git", "GitPython"),
    ("github", "PyGithub"),
    ("prompt_toolkit", "prompt_toolkit"),
)

_OPTIONAL_AI_PACKAGES: tuple[tuple[str, str], ...] = (
    ("chromadb", "chromadb"),
    ("sentence_transformers", "sentence-transformers"),
    ("tree_sitter", "tree-sitter"),
    ("tree_sitter_python", "tree-sitter-python"),
)


class CheckStatus(str, Enum):
    """Status of an environment or dependency check."""

    OK = "ok"
    WARN = "warn"
    MISSING = "missing"
    ERROR = "error"


class DependencyCheck(BaseModel):
    """Result of checking a single runtime, tool, or package."""

    name: str
    required: bool
    status: CheckStatus
    detail: str
    install_hint: str = ""


class EnvironmentReport(BaseModel):
    """Aggregated environment and service readiness checks."""

    python_check: DependencyCheck
    git_check: DependencyCheck
    config_dir_check: DependencyCheck
    required_packages: list[DependencyCheck] = Field(default_factory=list)
    optional_packages: list[DependencyCheck] = Field(default_factory=list)
    ollama_binary_check: DependencyCheck
    ollama_service_check: DependencyCheck
    ollama_model_check: DependencyCheck
    installed_models: list[str] = Field(default_factory=list)
    embedding_model_check: DependencyCheck
    github_auth_check: DependencyCheck


def _is_package_importable(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def _is_embedding_cached(model_name: str) -> bool:
    """Check if a SentenceTransformers / HuggingFace model exists locally without downloading."""
    local_path = Path(model_name)
    if local_path.exists():
        return True
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    hub_dir = hf_home / "hub"
    slug = f"models--{model_name.replace('/', '--')}"
    return (hub_dir / slug).exists()


def validate_github_token(token: str) -> tuple[bool, str]:
    """Validate a GitHub personal access token without logging or displaying it."""
    if not token.strip():
        return False, "Token cannot be empty."
    try:
        client = Github(auth=Auth.Token(token.strip()))
        login = client.get_user().login
        return True, f"Authenticated as @{login}"
    except GithubException as exc:
        status = getattr(exc, "status", None)
        if status == 401:
            return False, "Invalid or expired GitHub token (HTTP 401)."
        return False, f"GitHub token validation failed (HTTP {status})."
    except Exception as exc:
        return False, f"Could not reach GitHub to validate token: {exc}"


def inspect_environment(
    settings: OpenBagSettings | None = None,
    config_path: Path | None = None,
) -> EnvironmentReport:
    """Inspect Python, Git, packages, Ollama, embeddings, and GitHub config without downloading."""
    cfg = settings or get_settings()
    target_cfg = config_path or get_user_config_path()

    py_ok = sys.version_info >= (3, 10)
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    python_check = DependencyCheck(
        name="Python environment",
        required=True,
        status=CheckStatus.OK if py_ok else CheckStatus.ERROR,
        detail=f"Python {py_ver}" + ("" if py_ok else " (requires >=3.10)"),
        install_hint="" if py_ok else "Install Python 3.10 or newer.",
    )

    git_bin = shutil.which("git")
    git_check = DependencyCheck(
        name="Git",
        required=True,
        status=CheckStatus.OK if git_bin else CheckStatus.MISSING,
        detail=git_bin or "Not found in PATH",
        install_hint="" if git_bin else "Install Git: https://git-scm.com/downloads",
    )

    cfg_dir = target_cfg.parent
    cfg_writable = os.access(cfg_dir if cfg_dir.exists() else cfg_dir.parent, os.W_OK)
    config_dir_check = DependencyCheck(
        name="Config directory",
        required=True,
        status=CheckStatus.OK if cfg_writable else CheckStatus.ERROR,
        detail=str(target_cfg),
        install_hint="" if cfg_writable else f"Ensure {cfg_dir} is writable.",
    )

    req_checks: list[DependencyCheck] = []
    for mod, pkg in _REQUIRED_PACKAGES:
        ok = _is_package_importable(mod)
        req_checks.append(
            DependencyCheck(
                name=pkg,
                required=True,
                status=CheckStatus.OK if ok else CheckStatus.MISSING,
                detail="Installed" if ok else "Missing",
                install_hint="" if ok else f"pip install {pkg}",
            )
        )

    opt_checks: list[DependencyCheck] = []
    for mod, pkg in _OPTIONAL_AI_PACKAGES:
        ok = _is_package_importable(mod)
        opt_checks.append(
            DependencyCheck(
                name=pkg,
                required=False,
                status=CheckStatus.OK if ok else CheckStatus.MISSING,
                detail="Installed" if ok else "Not installed",
                install_hint="" if ok else f"pip install {pkg}",
            )
        )

    ollama_bin = shutil.which("ollama")
    ollama_binary_check = DependencyCheck(
        name="Ollama CLI",
        required=False,
        status=CheckStatus.OK if ollama_bin else CheckStatus.WARN,
        detail=ollama_bin or "Not found in PATH",
        install_hint="" if ollama_bin else "Install Ollama from https://ollama.com/",
    )

    installed_models: list[str] = []
    client = OllamaClient(base_url=cfg.ollama_base_url, model=cfg.ollama_model, timeout=1.0)
    try:
        installed_models = client.list_models()
        ollama_service_check = DependencyCheck(
            name="Ollama service",
            required=False,
            status=CheckStatus.OK,
            detail=f"Connected ({cfg.ollama_base_url})",
        )
        if client.is_model_available(cfg.ollama_model, installed_models=installed_models):
            ollama_model_check = DependencyCheck(
                name=f"LLM model ({cfg.ollama_model})",
                required=False,
                status=CheckStatus.OK,
                detail="Installed",
            )
        else:
            ollama_model_check = DependencyCheck(
                name=f"LLM model ({cfg.ollama_model})",
                required=False,
                status=CheckStatus.WARN,
                detail="Not installed",
                install_hint=f"ollama pull {cfg.ollama_model}",
            )
    except LLMError as exc:
        ollama_service_check = DependencyCheck(
            name="Ollama service",
            required=False,
            status=CheckStatus.WARN,
            detail=str(exc),
            install_hint="Start Ollama with: ollama serve",
        )
        ollama_model_check = DependencyCheck(
            name=f"LLM model ({cfg.ollama_model})",
            required=False,
            status=CheckStatus.WARN,
            detail="Cannot verify while Ollama is offline",
            install_hint=f"ollama pull {cfg.ollama_model}",
        )

    emb_cached = _is_embedding_cached(cfg.embedding_model)
    embedding_model_check = DependencyCheck(
        name=f"Embedding model ({cfg.embedding_model})",
        required=False,
        status=CheckStatus.OK if emb_cached else CheckStatus.WARN,
        detail="Cached locally" if emb_cached else "Not cached locally yet",
        install_hint=(
            ""
            if emb_cached
            else (
                "Download manually when ready: python -c "
                f'"from sentence_transformers import SentenceTransformer; '
                f"SentenceTransformer('{cfg.embedding_model}')\""
            )
        ),
    )

    has_token = cfg.github_token is not None and bool(cfg.github_token.get_secret_value())
    github_auth_check = DependencyCheck(
        name="GitHub authentication",
        required=False,
        status=CheckStatus.OK if has_token else CheckStatus.WARN,
        detail="Token configured (masked)" if has_token else "Not configured (unauthenticated)",
        install_hint="" if has_token else "Optional: set OPENBAG_GITHUB_TOKEN for higher limits.",
    )

    return EnvironmentReport(
        python_check=python_check,
        git_check=git_check,
        config_dir_check=config_dir_check,
        required_packages=req_checks,
        optional_packages=opt_checks,
        ollama_binary_check=ollama_binary_check,
        ollama_service_check=ollama_service_check,
        ollama_model_check=ollama_model_check,
        installed_models=installed_models,
        embedding_model_check=embedding_model_check,
        github_auth_check=github_auth_check,
    )


def _status_badge(status: CheckStatus) -> str:
    if status == CheckStatus.OK:
        return "[green]✓[/green]"
    if status == CheckStatus.WARN:
        return "[yellow]⚠[/yellow]"
    return "[red]✗[/red]"


def render_environment_report(console: Console, report: EnvironmentReport) -> None:
    """Render environment and dependency check results in a Rich table."""
    table = Table(title="OpenBag Environment Check", show_header=True, header_style="bold cyan")
    table.add_column("Status", width=6)
    table.add_column("Component", style="bold")
    table.add_column("Type")
    table.add_column("Details")

    core_items = [
        report.python_check,
        report.git_check,
        report.config_dir_check,
        *report.required_packages,
        *report.optional_packages,
        report.ollama_binary_check,
        report.ollama_service_check,
        report.ollama_model_check,
        report.embedding_model_check,
        report.github_auth_check,
    ]
    for item in core_items:
        kind = "Required" if item.required else "Optional"
        detail = item.detail
        if item.install_hint:
            detail = f"{detail} — [dim]{item.install_hint}[/dim]"
        table.add_row(_status_badge(item.status), item.name, kind, detail)

    console.print(table)


def _render_setup_summary(
    console: Console,
    report: EnvironmentReport,
    config_path: Path,
    github_status: str,
) -> None:
    """Display the final setup completion summary and suggested next commands."""
    req_ok = all(p.status == CheckStatus.OK for p in report.required_packages)
    emb_line = (
        f"{_status_badge(report.embedding_model_check.status)} Embedding model "
        f"({report.embedding_model_check.detail})"
    )
    if report.embedding_model_check.status != CheckStatus.OK:
        emb_line += "\n  [dim]Will download automatically on first 'openbag analyze'[/dim]"

    lines = [
        f"{_status_badge(report.python_check.status)} Python environment",
        f"{_status_badge(report.git_check.status)} Git",
        f"{_status_badge(CheckStatus.OK if req_ok else CheckStatus.MISSING)} OpenBag dependencies",
        f"{_status_badge(report.ollama_service_check.status)} Ollama connection",
        f"{_status_badge(report.ollama_model_check.status)} LLM model",
        emb_line,
        "[green]✓[/green] Developer profile",
        f"{github_status}",
    ]
    console.print(Panel("\n".join(lines), title="OpenBag Setup Complete", border_style="green"))
    console.print(f"[dim]Configuration stored at: {config_path}[/dim]")
    console.print(
        "\n[bold]Suggested next commands:[/bold]\n"
        "  • [cyan]openbag analyze .[/cyan]\n"
        '  • [cyan]openbag ask "Explain this repository"[/cyan]\n'
        "  • [cyan]openbag recommend[/cyan]\n"
        "  • [cyan]openbag start-contributing[/cyan]"
    )


_CODING_MODEL_KEYWORDS: tuple[str, ...] = (
    "coder",
    "code",
    "starcoder",
    "codellama",
    "deepseek-coder",
)


def _detect_ollama_models(base_url: str, timeout: float = 2.0) -> list[str]:
    """Query ``<base_url>/api/tags`` and return installed Ollama model names."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        response = httpx.get(url, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError, TypeError):
        return []

    raw_models = payload.get("models", []) if isinstance(payload, dict) else []
    models: list[str] = []
    for item in raw_models:
        if isinstance(item, dict):
            name = item.get("name")
            if isinstance(name, str) and name.strip():
                models.append(name.strip())
    return models


def _pick_default_ollama_model(models: list[str]) -> str:
    """Return the first coding-oriented model if present, else the first installed model."""
    for model in models:
        lowered = model.lower()
        if any(keyword in lowered for keyword in _CODING_MODEL_KEYWORDS):
            return model
    return models[0]


def run_setup_wizard(
    console: Console,
    check_only: bool = False,
    non_interactive: bool = False,
    advanced: bool = False,
    config_path: Path | None = None,
    prompt_fn: Callable[[str, str], str] | None = None,
    secret_prompt_fn: Callable[[str], str] | None = None,
    token_validator: Callable[[str], tuple[bool, str]] | None = None,
) -> bool:
    """Run the OpenBag setup check or guided interactive configuration wizard.

    Returns True if setup/checks completed, False if cancelled or failed to save.
    """
    settings = get_settings()
    target_cfg = config_path or get_user_config_path()
    report = inspect_environment(settings=settings, config_path=target_cfg)

    render_environment_report(console, report)

    if check_only or non_interactive:
        if non_interactive:
            console.print(f"\n[dim]Non-interactive check complete. Config path: {target_cfg}[/dim]")
        return True

    ask = prompt_fn or (lambda label, default: typer.prompt(label, default=default))
    ask_secret = secret_prompt_fn or (lambda label: getpass.getpass(f"{label}: "))
    validate_tok = token_validator or validate_github_token

    console.print(
        Panel(
            "Configure your OpenBag preferences. Type [bold]skip[/bold] to keep a default, "
            "[bold]back[/bold] to return to the previous step, or [bold]cancel[/bold] to exit "
            "without saving.",
            title="Guided Setup",
            border_style="cyan",
        )
    )

    initial_languages = ", ".join(settings.dev_languages)
    state: dict[str, str] = {
        "languages": initial_languages or "Python, JavaScript",
        "experience": settings.dev_experience.value,
        "knowledge": ", ".join(settings.dev_knowledge),
        "ollama_model": settings.ollama_model,
        "ollama_base_url": settings.ollama_base_url,
        "embedding_model": settings.embedding_model,
    }
    initial_state = {**state, "languages": initial_languages}
    changed_keys: set[str] = set()
    has_existing_token = settings.github_token is not None and bool(
        settings.github_token.get_secret_value()
    )
    new_token: str | None = None
    clear_token = False
    github_summary = (
        "[green]✓[/green] GitHub authentication preserved"
        if has_existing_token
        else "[dim]ℹ GitHub authentication skipped (optional for public repos)[/dim]"
    )

    if advanced:
        steps: list[tuple[str, str]] = [
            ("languages", "Preferred programming languages (comma-separated)"),
            ("experience", "Developer experience level (beginner / intermediate / advanced)"),
            ("knowledge", "Known skills & technologies (comma-separated)"),
            ("ollama_model", "Default Ollama LLM model"),
            ("ollama_base_url", "Ollama endpoint URL"),
            ("embedding_model", "Embedding model"),
            ("github", "GitHub authentication"),
        ]
    else:
        console.print(
            "[dim]Tip: Run [bold]openbag setup --advanced[/bold] to customize endpoint URL, "
            "embedding model, skills, or GitHub token.[/dim]"
        )
        steps = [
            ("languages", "Preferred programming languages (comma-separated)"),
            ("ollama_model", "Default Ollama LLM model"),
        ]

    idx = 0
    while idx < len(steps):
        key, label = steps[idx]
        try:
            if key == "github":
                console.print(
                    "\n[dim]A GitHub token raises API rate limits and enables private repo "
                    "access. Input is hidden and never printed.[/dim]"
                )
                prompt_text = (
                    "GitHub token action [keep/replace/clear/skip]"
                    if has_existing_token
                    else "Configure GitHub personal access token? [yes/skip/back/cancel]"
                )
                action = ask(prompt_text, "keep" if has_existing_token else "skip").strip().lower()
                if action == "cancel":
                    console.print("[yellow]Setup cancelled. No changes were saved.[/yellow]")
                    return False
                if action == "back":
                    idx = max(0, idx - 1)
                    continue
                if action in {"skip", "keep", "no", "n"}:
                    idx += 1
                    continue
                if action == "clear":
                    clear_token = True
                    new_token = None
                    github_summary = "[yellow]⚠[/yellow] GitHub authentication cleared"
                    idx += 1
                    continue
                if action in {"yes", "y", "replace"}:
                    raw_token = ask_secret("Enter GitHub Personal Access Token (hidden)")
                    if not raw_token.strip():
                        console.print("[yellow]Empty token ignored; skipping.[/yellow]")
                        idx += 1
                        continue
                    ok, msg = validate_tok(raw_token)
                    if ok:
                        console.print(f"[green]{msg}[/green]")
                        new_token = raw_token.strip()
                        clear_token = False
                        github_summary = f"[green]✓[/green] GitHub authentication ({msg})"
                        idx += 1
                    else:
                        console.print(f"[red]{msg}[/red]")
                        continue
                else:
                    console.print("[yellow]Please choose keep, replace, clear, or skip.[/yellow]")
                    continue
                continue

            if key == "ollama_model":
                detected_models = _detect_ollama_models(state["ollama_base_url"])
                if detected_models:
                    default_model = _pick_default_ollama_model(detected_models)
                    default_idx = detected_models.index(default_model) + 1
                    console.print("\n[bold cyan]Detected local Ollama models:[/bold cyan]")
                    for num, model_name in enumerate(detected_models, start=1):
                        tag = " [green](recommended)[/green]" if model_name == default_model else ""
                        console.print(f"  [bold]{num}[/bold]. {model_name}{tag}")
                    raw_val = ask("Select Ollama model number or name", str(default_idx)).strip()
                    low_val = raw_val.lower()
                    if low_val == "cancel":
                        console.print("[yellow]Setup cancelled. No changes were saved.[/yellow]")
                        return False
                    if low_val == "back":
                        idx = max(0, idx - 1)
                        continue
                    if low_val == "skip":
                        idx += 1
                        continue
                    if raw_val.isdigit():
                        choice = int(raw_val)
                        if 1 <= choice <= len(detected_models):
                            raw_val = detected_models[choice - 1]
                        else:
                            console.print(
                                f"[red]Please choose a number between 1 and "
                                f"{len(detected_models)}, or enter a model name.[/red]"
                            )
                            continue
                    elif not raw_val:
                        raw_val = default_model

                    state[key] = raw_val
                    if raw_val != initial_state[key]:
                        changed_keys.add(key)
                    else:
                        changed_keys.discard(key)
                    idx += 1
                    continue

                console.print(
                    "[dim]No local Ollama models detected (Ollama offline or no models "
                    "pulled). Enter a model name manually.[/dim]"
                )

            if key == "languages":
                console.print(
                    "[dim]OpenBag uses your preferred languages to recommend matching "
                    "issues and repositories.[/dim]"
                )

            raw_val = ask(label, state[key]).strip()
            low_val = raw_val.lower()
            if low_val == "cancel":
                console.print("[yellow]Setup cancelled. No changes were saved.[/yellow]")
                return False
            if low_val == "back":
                idx = max(0, idx - 1)
                continue
            if low_val == "skip":
                idx += 1
                continue

            if key == "experience":
                try:
                    DifficultyLevel(low_val)
                    raw_val = low_val
                except ValueError:
                    console.print(
                        "[red]Invalid experience level. Choose beginner, intermediate, "
                        "or advanced.[/red]"
                    )
                    continue

            state[key] = raw_val
            if raw_val != initial_state[key]:
                changed_keys.add(key)
            else:
                changed_keys.discard(key)
            idx += 1
        except (EOFError, KeyboardInterrupt):
            console.print("\n[yellow]Setup cancelled. No changes were saved.[/yellow]")
            return False

    updates: dict[str, str] = {}
    if "languages" in changed_keys:
        langs = [s.strip() for s in state["languages"].split(",") if s.strip()]
        updates["OPENBAG_DEV_LANGUAGES"] = json.dumps(langs)
    if "experience" in changed_keys:
        updates["OPENBAG_DEV_EXPERIENCE"] = state["experience"]
    if "knowledge" in changed_keys:
        know = [s.strip() for s in state["knowledge"].split(",") if s.strip()]
        updates["OPENBAG_DEV_KNOWLEDGE"] = json.dumps(know)
    if "ollama_model" in changed_keys:
        updates["OPENBAG_OLLAMA_MODEL"] = state["ollama_model"]
    if "ollama_base_url" in changed_keys:
        updates["OPENBAG_OLLAMA_BASE_URL"] = state["ollama_base_url"]
    if "embedding_model" in changed_keys:
        updates["OPENBAG_EMBEDDING_MODEL"] = state["embedding_model"]
    if new_token is not None:
        updates["OPENBAG_GITHUB_TOKEN"] = new_token
    elif clear_token:
        updates["OPENBAG_GITHUB_TOKEN"] = ""

    review = Table(title="Review Configuration Changes", show_header=True, header_style="bold cyan")
    review.add_column("Setting", style="bold")
    review.add_column("Value")
    if not updates:
        review.add_row("Changes", "Keep all existing configuration values")
    else:
        for k, v in updates.items():
            display = "*** (configured)" if k == "OPENBAG_GITHUB_TOKEN" and v else (v or "Cleared")
            review.add_row(k, display)
    console.print(review)
    console.print(
        f"[dim](Existing/default values not listed above are kept unchanged in "
        f"{target_cfg.name}: experience={state['experience']}, "
        f"endpoint={state['ollama_base_url']}, "
        f"embedding={state['embedding_model']}.)[/dim]"
    )

    try:
        confirm = ask(f"Save configuration to {target_cfg}? [Y/n]", "y").strip().lower()
    except (EOFError, KeyboardInterrupt):
        console.print("\n[yellow]Setup cancelled. No changes were saved.[/yellow]")
        return False

    if confirm not in {"y", "yes", ""}:
        console.print("[yellow]Setup cancelled. No changes were saved.[/yellow]")
        return False

    try:
        saved_path = save_user_config(updates, config_path=target_cfg)
    except OSError as exc:
        console.print(
            Panel(
                f"Failed to save configuration to '{target_cfg}': {exc}\n"
                "Any previous configuration remains unchanged.",
                title="Save Error",
                border_style="red",
            )
        )
        return False

    final_report = inspect_environment(
        settings=OpenBagSettings(_env_file=saved_path),
        config_path=saved_path,
    )
    _render_setup_summary(console, final_report, saved_path, github_summary)
    return True
