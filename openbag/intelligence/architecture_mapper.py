"""Static repository architecture mapping: tree, modules, entry points, edges, and Mermaid."""

from __future__ import annotations

import ast
import json
import re
from collections import Counter
from pathlib import Path

import tomllib
from pydantic import BaseModel, Field

from openbag.intelligence.technology_detector import TechnologyDetector, TechnologySummary
from openbag.repository.loader import DEFAULT_IGNORED_DIRS, LoadedFile

_JS_IMPORT_RE = re.compile(r"""(?:import\s+.*?\s+from\s+|require\s*\(\s*)['"](\.[^'"]+)['"]""")
_JAVA_MAIN_RE = re.compile(r"public\s+static\s+void\s+main\s*\(\s*String\s*(?:\[\]|\.\.\.)")
_SPRING_BOOT_RE = re.compile(r"@SpringBootApplication\b")


class ImportantModule(BaseModel):
    """A key repository file/module with an evidence-backed role."""

    path: str
    role: str
    reason: str


class EntryPoint(BaseModel):
    """A confirmed or likely application entry point."""

    target: str
    kind: str
    confidence: str
    evidence: str


class ModuleEdge(BaseModel):
    """A static internal import relationship between two repository files."""

    source: str
    target: str
    kind: str = "import"


class ArchitectureReport(BaseModel):
    """Structured repository architecture report."""

    repo_name: str
    overview: str
    directory_tree: str
    technologies: TechnologySummary
    important_modules: list[ImportantModule] = Field(default_factory=list)
    entry_points: list[EntryPoint] = Field(default_factory=list)
    module_relationships: list[ModuleEdge] = Field(default_factory=list)
    mermaid_diagram: str = ""
    limitations: list[str] = Field(default_factory=list)


def _is_ignored_path(path: str) -> bool:
    parts = Path(path).parts
    if any(part in DEFAULT_IGNORED_DIRS for part in parts[:-1]):
        return True
    if Path(path).name in DEFAULT_IGNORED_DIRS:
        return True
    return path.endswith(".pyc")


def generate_directory_tree(
    paths: list[str],
    max_depth: int = 3,
    max_entries: int = 120,
) -> tuple[str, int]:
    """Build a readable ASCII directory tree, returning `(tree_text, omitted_count)`."""
    clean_paths = sorted({p.strip("/") for p in paths if p.strip("/") and not _is_ignored_path(p)})
    if not clean_paths:
        return "(empty repository)", 0

    tree: dict[str, dict] = {}
    for rel_path in clean_paths:
        node = tree
        for part in Path(rel_path).parts:
            node = node.setdefault(part, {})

    lines: list[str] = ["."]
    omitted = 0
    emitted = 0

    def _walk(node: dict[str, dict], prefix: str, depth: int) -> None:
        nonlocal omitted, emitted
        items = sorted(node.items(), key=lambda kv: (0 if kv[1] else 1, kv[0].lower()))
        for idx, (name, children) in enumerate(items):
            if emitted >= max_entries:
                omitted += _count_leaves(children) if children else 1
                continue

            is_last = idx == len(items) - 1
            connector = "└── " if is_last else "├── "
            display = f"{name}/" if children else name
            lines.append(f"{prefix}{connector}{display}")
            emitted += 1

            if children:
                if depth >= max_depth:
                    hidden = _count_leaves(children)
                    if hidden > 0:
                        ext_prefix = prefix + ("    " if is_last else "│   ")
                        lines.append(
                            f"{ext_prefix}└── ... ({hidden} items omitted at depth {depth})"
                        )
                        omitted += hidden
                else:
                    ext_prefix = prefix + ("    " if is_last else "│   ")
                    _walk(children, ext_prefix, depth + 1)

    _walk(tree, "", 1)
    if omitted > 0 and emitted >= max_entries:
        lines.append(f"... ({omitted} additional entries omitted)")
    return "\n".join(lines), omitted


def _count_leaves(node: dict[str, dict]) -> int:
    if not node:
        return 1
    return sum(_count_leaves(child) if child else 1 for child in node.values())


def _build_python_module_map(loaded_files: list[LoadedFile]) -> dict[str, str]:
    """Map dotted Python module names (e.g. `openbag.config`) to repo file paths."""
    mapping: dict[str, str] = {}
    for lf in loaded_files:
        if lf.language != "python":
            continue
        p = Path(lf.path)
        if p.name == "__init__.py":
            mod = ".".join(p.parent.parts)
            if mod:
                mapping[mod] = lf.path
        else:
            mod = ".".join(p.with_suffix("").parts)
            if mod:
                mapping[mod] = lf.path
    return mapping


def _resolve_python_import(
    source_path: str,
    module: str | None,
    level: int,
    module_map: dict[str, str],
) -> str | None:
    """Resolve an absolute or relative Python import to an internal repository file path."""
    if level > 0:
        pkg_parts = list(Path(source_path).parent.parts)
        up = level - 1
        if up > len(pkg_parts):
            return None
        base_parts = pkg_parts[: len(pkg_parts) - up] if up > 0 else pkg_parts
        target_parts = base_parts + (module.split(".") if module else [])
        candidate = ".".join(target_parts)
        return module_map.get(candidate)

    if not module:
        return None
    if module in module_map:
        return module_map[module]
    # Try parent package if importing a symbol from a module
    parts = module.split(".")
    while len(parts) > 1:
        parts.pop()
        parent = ".".join(parts)
        if parent in module_map:
            return module_map[parent]
    return None


def _has_python_main_guard(content: str) -> bool:
    """Check via AST whether a Python file contains `if __name__ == '__main__':`."""
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
            left = node.test.left
            if (
                isinstance(left, ast.Name)
                and left.id == "__name__"
                and len(node.test.comparators) == 1
                and isinstance(node.test.comparators[0], ast.Constant)
                and node.test.comparators[0].value == "__main__"
            ):
                return True
    return False


def _sanitize_mermaid_id(label: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]", "_", label)
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"n_{cleaned}"
    return cleaned


def _escape_mermaid_label(text: str) -> str:
    return text.replace('"', "'").replace("\n", " ")


def format_markdown_report(report: ArchitectureReport) -> str:
    """Render an `ArchitectureReport` as standalone Markdown."""
    langs_line = (
        ", ".join(f"{k} ({v})" for k, v in report.technologies.languages.items()) or "None detected"
    )
    fw_line = ", ".join(f.name for f in report.technologies.frameworks) or "None detected"
    pm_line = ", ".join(report.technologies.package_managers) or "None detected"
    bt_line = ", ".join(report.technologies.build_tools) or "None detected"
    lines: list[str] = [
        f"# Architecture Map: {report.repo_name}",
        "",
        "## 1. Repository Overview",
        "",
        report.overview,
        "",
        "## 2. Directory Tree",
        "",
        "```text",
        report.directory_tree,
        "```",
        "",
        "## 3. Detected Languages & Technologies",
        "",
        f"- **Languages**: {langs_line}",
        f"- **Frameworks**: {fw_line}",
        f"- **Package Managers**: {pm_line}",
        f"- **Build Tools**: {bt_line}",
        "",
        "## 4. Important Modules",
        "",
    ]

    if report.important_modules:
        lines.append("| Module | Role | Evidence |")
        lines.append("|---|---|---|")
        for mod in report.important_modules:
            lines.append(f"| `{mod.path}` | {mod.role} | {mod.reason} |")
    else:
        lines.append("No key modules identified.")

    lines.extend(["", "## 5. Application Entry Points", ""])
    if report.entry_points:
        for ep in report.entry_points:
            lines.append(f"- `{ep.target}` ({ep.kind}, **{ep.confidence}**): {ep.evidence}")
    else:
        lines.append("No explicit entry points detected.")

    lines.extend(["", "## 6. Internal Module Relationships", ""])
    if report.module_relationships:
        for edge in report.module_relationships[:40]:
            lines.append(f"- `{edge.source}` -> `{edge.target}` ({edge.kind})")
        if len(report.module_relationships) > 40:
            lines.append(f"- ... ({len(report.module_relationships) - 40} more relationships)")
    else:
        lines.append("No internal module import relationships detected.")

    lines.extend(
        [
            "",
            "## 7. Architecture Diagram",
            "",
            "```mermaid",
            report.mermaid_diagram,
            "```",
            "",
            "## 8. Limitations & Warnings",
            "",
        ]
    )
    if report.limitations:
        for lim in report.limitations:
            lines.append(f"- {lim}")
    else:
        lines.append("- None reported.")

    return "\n".join(lines) + "\n"


class ArchitectureMapper:
    """Builds static repository architecture maps, relationships, and Mermaid diagrams."""

    def detect_entry_points(
        self,
        loaded_files: list[LoadedFile],
        all_paths: list[str],
    ) -> list[EntryPoint]:
        """Detect confirmed and likely entry points without executing repository code."""
        entries: list[EntryPoint] = []
        seen: set[tuple[str, str]] = set()

        def _add(target: str, kind: str, confidence: str, evidence: str) -> None:
            key = (target, kind)
            if key not in seen:
                seen.add(key)
                entries.append(
                    EntryPoint(target=target, kind=kind, confidence=confidence, evidence=evidence)
                )

        file_map = {lf.path: lf for lf in loaded_files}

        # Check pyproject.toml console scripts
        if "pyproject.toml" in file_map:
            try:
                data = tomllib.loads(file_map["pyproject.toml"].content)
                scripts = data.get("project", {}).get("scripts", {})
                if isinstance(scripts, dict):
                    for name, target in scripts.items():
                        _add(
                            f"{name} -> {target}",
                            "console_script",
                            "confirmed",
                            "Declared in pyproject.toml [project.scripts]",
                        )
            except tomllib.TOMLDecodeError:
                pass

        # Check package.json scripts / main / bin
        if "package.json" in file_map:
            try:
                pkg = json.loads(file_map["package.json"].content)
                if isinstance(pkg, dict):
                    if isinstance(pkg.get("main"), str):
                        _add(
                            pkg["main"],
                            "node_entry",
                            "confirmed",
                            "Declared as 'main' in package.json",
                        )
                    scripts = pkg.get("scripts", {})
                    if isinstance(scripts, dict):
                        for key in ("start", "dev"):
                            if key in scripts:
                                _add(
                                    f"npm run {key} ({scripts[key]})",
                                    "node_script",
                                    "confirmed",
                                    f"Declared in package.json scripts.{key}",
                                )
            except json.JSONDecodeError:
                pass

        for lf in loaded_files:
            name = Path(lf.path).name
            if lf.language == "python":
                if name == "__main__.py":
                    _add(
                        lf.path,
                        "python_dunder_main",
                        "confirmed",
                        "Python package __main__.py entrypoint",
                    )
                elif _has_python_main_guard(lf.content):
                    _add(
                        lf.path,
                        "python_main",
                        "confirmed",
                        "Contains `if __name__ == '__main__':` block",
                    )
                elif name in {"main.py", "app.py", "wsgi.py", "asgi.py", "manage.py"}:
                    _add(
                        lf.path,
                        "framework_startup",
                        "likely",
                        f"Conventional Python startup filename '{name}'",
                    )
            elif lf.language in {"javascript", "typescript"}:
                if name in {"index.js", "index.ts", "server.js", "server.ts", "app.ts", "app.js"}:
                    _add(
                        lf.path,
                        "node_entry",
                        "likely",
                        f"Conventional Node.js entry filename '{name}'",
                    )
            elif lf.language == "java":
                if _JAVA_MAIN_RE.search(lf.content):
                    _add(
                        lf.path,
                        "java_main",
                        "confirmed",
                        "Contains `public static void main` method",
                    )
                elif _SPRING_BOOT_RE.search(lf.content):
                    _add(
                        lf.path,
                        "framework_startup",
                        "confirmed",
                        "Annotated with `@SpringBootApplication`",
                    )

        return entries

    def identify_important_modules(
        self,
        loaded_files: list[LoadedFile],
        entry_points: list[EntryPoint],
        tech: TechnologySummary,
    ) -> list[ImportantModule]:
        """Identify key modules with explicit structural or AST evidence."""
        modules: list[ImportantModule] = []
        seen: set[str] = set()
        ep_paths = {ep.target for ep in entry_points}

        def _add(path: str, role: str, reason: str) -> None:
            if path not in seen:
                seen.add(path)
                modules.append(ImportantModule(path=path, role=role, reason=reason))

        for dep_file in tech.dependency_files:
            _add(dep_file, "build_dependency", "Dependency or lockfile manifest")

        for lf in loaded_files:
            p = lf.path
            low = p.lower()
            name = Path(low).name

            if p in ep_paths:
                _add(p, "entry_point", "Detected application entry point")
            elif "tests/" in low or name.startswith("test_") or name.endswith("_test.py"):
                _add(p, "test", "Automated test module")
            elif "cli" in Path(low).parts or "typer.typer" in lf.content.lower():
                _add(p, "cli", "CLI command or terminal interface module")
            elif name in {"config.py", "settings.py"} or "basesettings" in lf.content.lower():
                _add(p, "configuration", "Application configuration and settings")
            elif any(seg in low for seg in ("vectorstore", "database", "chroma", "db.py")):
                _add(p, "storage", "Database or vector store integration")
            elif any(seg in low for seg in ("routes", "router", "controller", "api.py")):
                _add(p, "api_route", "API route or controller module")
            elif any(seg in low for seg in ("intelligence", "rag", "engine", "pipeline", "llm")):
                _add(p, "service", "Core domain or AI processing pipeline")

        return modules[:30]

    def extract_module_relationships(
        self,
        loaded_files: list[LoadedFile],
    ) -> tuple[list[ModuleEdge], list[str]]:
        """Extract internal static import edges and report unsupported languages."""
        edges: list[ModuleEdge] = []
        seen: set[tuple[str, str, str]] = set()
        limitations: list[str] = []

        py_map = _build_python_module_map(loaded_files)
        js_paths = {lf.path for lf in loaded_files if lf.language in {"javascript", "typescript"}}
        unsupported_langs: set[str] = set()

        for lf in loaded_files:
            if lf.language == "python":
                try:
                    tree = ast.parse(lf.content)
                except SyntaxError as exc:
                    limitations.append(f"Skipped Python import analysis for {lf.path}: {exc}")
                    continue

                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            target = _resolve_python_import(lf.path, alias.name, 0, py_map)
                            if target and target != lf.path:
                                key = (lf.path, target, "import")
                                if key not in seen:
                                    seen.add(key)
                                    edges.append(
                                        ModuleEdge(source=lf.path, target=target, kind="import")
                                    )
                    elif isinstance(node, ast.ImportFrom):
                        kind = "relative_import" if node.level > 0 else "import"
                        targets: list[str] = []
                        for alias in node.names:
                            sub_mod = f"{node.module}.{alias.name}" if node.module else alias.name
                            sub_target = _resolve_python_import(
                                lf.path, sub_mod, node.level, py_map
                            )
                            if sub_target:
                                targets.append(sub_target)
                        if not targets:
                            base_target = _resolve_python_import(
                                lf.path, node.module, node.level, py_map
                            )
                            if base_target:
                                targets.append(base_target)
                        for target in targets:
                            if target != lf.path:
                                key = (lf.path, target, kind)
                                if key not in seen:
                                    seen.add(key)
                                    edges.append(
                                        ModuleEdge(source=lf.path, target=target, kind=kind)
                                    )

            elif lf.language in {"javascript", "typescript"}:
                base_dir = Path(lf.path).parent
                for match in _JS_IMPORT_RE.finditer(lf.content):
                    rel_target = match.group(1)
                    resolved = (base_dir / rel_target).as_posix()
                    for suffix in ("", ".ts", ".tsx", ".js", ".jsx", "/index.ts", "/index.js"):
                        cand = f"{resolved}{suffix}"
                        if cand in js_paths and cand != lf.path:
                            key = (lf.path, cand, "js_import")
                            if key not in seen:
                                seen.add(key)
                                edges.append(
                                    ModuleEdge(source=lf.path, target=cand, kind="js_import")
                                )
                            break
            elif lf.language not in {"markdown", "json", "toml", "yaml", "text", "unknown"}:
                unsupported_langs.add(lf.language)

        if unsupported_langs:
            langs = ", ".join(sorted(unsupported_langs))
            limitations.append(f"Static module relationship analysis is unavailable for: {langs}.")

        edges.sort(key=lambda e: (e.source, e.target))
        return edges, limitations

    def generate_mermaid_diagram(
        self,
        repo_name: str,
        edges: list[ModuleEdge],
        entry_points: list[EntryPoint],
        max_nodes: int = 25,
    ) -> tuple[str, bool]:
        """Generate a valid Mermaid `flowchart TD` diagram capped at `max_nodes`."""
        lines = ["flowchart TD"]
        truncated = False

        if not edges:
            lines.append(
                "    %% Note: No static internal import edges detected; showing entry points"
            )
            root_id = _sanitize_mermaid_id(repo_name)
            lines.append(f'    {root_id}["{_escape_mermaid_label(repo_name)}"]')
            for ep in entry_points[:max_nodes]:
                ep_id = _sanitize_mermaid_id(ep.target)
                lines.append(f'    {ep_id}["{_escape_mermaid_label(ep.target)}"]')
                lines.append(f"    {root_id} --> {ep_id}")
            return "\n".join(lines), False

        degree: Counter[str] = Counter()
        for edge in edges:
            degree[edge.source] += 1
            degree[edge.target] += 1

        ranked_nodes = [node for node, _ in degree.most_common()]
        if len(ranked_nodes) > max_nodes:
            truncated = True
        allowed_nodes = set(ranked_nodes[:max_nodes])

        if truncated:
            lines.append(
                f"    %% Note: Diagram limited to top {max_nodes} of {len(ranked_nodes)} modules"
            )

        for node in sorted(allowed_nodes):
            node_id = _sanitize_mermaid_id(node)
            lines.append(f'    {node_id}["{_escape_mermaid_label(node)}"]')

        seen_edges: set[tuple[str, str]] = set()
        for edge in edges:
            if edge.source not in allowed_nodes or edge.target not in allowed_nodes:
                continue
            pair = (edge.source, edge.target)
            if pair in seen_edges:
                continue
            seen_edges.add(pair)
            lines.append(
                f"    {_sanitize_mermaid_id(edge.source)} --> {_sanitize_mermaid_id(edge.target)}"
            )

        return "\n".join(lines), truncated

    def build_report(
        self,
        repo_name: str,
        loaded_files: list[LoadedFile],
        all_file_paths: list[str] | None = None,
        depth: int = 3,
        max_nodes: int = 25,
        overview: str | None = None,
    ) -> ArchitectureReport:
        """Assemble a complete static `ArchitectureReport`."""
        paths = all_file_paths if all_file_paths is not None else [lf.path for lf in loaded_files]
        tree_text, omitted = generate_directory_tree(paths, max_depth=depth)
        tech = TechnologyDetector().detect(repo_name, loaded_files, all_file_paths=paths)
        entry_points = self.detect_entry_points(loaded_files, paths)
        important_modules = self.identify_important_modules(loaded_files, entry_points, tech)
        edges, rel_limitations = self.extract_module_relationships(loaded_files)
        mermaid, diagram_truncated = self.generate_mermaid_diagram(
            repo_name,
            edges,
            entry_points,
            max_nodes=max_nodes,
        )

        limitations = list(rel_limitations)
        limitations.extend(tech.warnings)
        if omitted > 0:
            limitations.append(
                f"Directory tree omitted {omitted} entries due to depth ({depth}) or size limits."
            )
        if diagram_truncated:
            limitations.append(f"Mermaid diagram capped at {max_nodes} nodes for readability.")

        default_overview = (
            f"Repository `{repo_name}` contains {len(loaded_files)} processed files, "
            f"{len(entry_points)} detected entry point(s), and "
            f"{len(edges)} internal module relationship(s)."
        )

        return ArchitectureReport(
            repo_name=repo_name,
            overview=overview or default_overview,
            directory_tree=tree_text,
            technologies=tech,
            important_modules=important_modules,
            entry_points=entry_points,
            module_relationships=edges,
            mermaid_diagram=mermaid,
            limitations=limitations,
        )
