"""New contributor onboarding guide generation grounded in repository evidence."""

from __future__ import annotations

import json
import re
from pathlib import Path

import tomllib
from pydantic import BaseModel, Field

from openbag.intelligence.architecture_mapper import ArchitectureMapper, ArchitectureReport
from openbag.llm import LLMError, LLMProvider
from openbag.repository.loader import LoadedFile

_MAKEFILE_TARGET_RE = re.compile(r"^([a-zA-Z0-9_-]+)\s*:", re.MULTILINE)
_CODE_BLOCK_RE = re.compile(
    r"```(?:bash|sh|shell|zsh|console)?\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)


class ImportantFile(BaseModel):
    """A key repository file recommended for new contributors."""

    path: str
    purpose: str
    why_it_matters: str
    priority: int = Field(ge=1, le=5)


class RunInstruction(BaseModel):
    """A setup, configuration, or execution command."""

    category: str
    command: str
    source: str
    status: str  # "documented" or "suggested"
    notes: str = ""


class TestingInstruction(BaseModel):
    """A detected or suggested test command."""

    framework: str
    command: str
    source: str
    status: str  # "documented" or "suggested"


class ReadingRecommendation(BaseModel):
    """A prioritized reading step for newcomers."""

    order: int
    path: str
    reason: str


class OnboardingGuide(BaseModel):
    """Complete beginner-friendly onboarding guide for a repository."""

    repo_name: str
    overview: str
    structure_summary: str
    directory_tree: str
    important_files: list[ImportantFile] = Field(default_factory=list)
    run_instructions: list[RunInstruction] = Field(default_factory=list)
    testing_instructions: list[TestingInstruction] = Field(default_factory=list)
    reading_order: list[ReadingRecommendation] = Field(default_factory=list)
    first_contribution_steps: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


def _extract_readme_summary(loaded_files: list[LoadedFile]) -> str | None:
    """Return the first descriptive paragraph from README if available."""
    for lf in loaded_files:
        if Path(lf.path).name.lower().startswith("readme"):
            for line in lf.content.splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith(("#", "!", "[", ">", "```", "---")):
                    continue
                return stripped[:240]
    return None


def _extract_doc_commands(loaded_files: list[LoadedFile]) -> list[tuple[str, str]]:
    """Extract shell commands from code blocks in README / CONTRIBUTING docs."""
    results: list[tuple[str, str]] = []
    for lf in loaded_files:
        name = Path(lf.path).name.lower()
        if not (name.startswith("readme") or name.startswith("contributing")):
            continue
        for block in _CODE_BLOCK_RE.findall(lf.content):
            for raw_line in block.splitlines():
                cmd = raw_line.strip().lstrip("$ ").strip()
                if not cmd or cmd.startswith("#"):
                    continue
                results.append((cmd, lf.path))
    return results


def format_onboarding_markdown(guide: OnboardingGuide) -> str:
    """Render an `OnboardingGuide` as standalone Markdown."""
    lines: list[str] = [
        f"# Contributor Onboarding Guide: {guide.repo_name}",
        "",
        "## 1. Project Overview",
        "",
        guide.overview,
        "",
        "## 2. Project Structure",
        "",
        guide.structure_summary,
        "",
        "```text",
        guide.directory_tree,
        "```",
        "",
        "## 3. Important Files",
        "",
    ]

    if guide.important_files:
        lines.append("| Priority | File | Purpose | Why It Matters |")
        lines.append("|---|---|---|---|")
        for item in guide.important_files:
            lines.append(
                f"| P{item.priority} | `{item.path}` | {item.purpose} | {item.why_it_matters} |"
            )
    else:
        lines.append("No key files identified.")

    lines.extend(["", "## 4. How to Install and Run", ""])
    if guide.run_instructions:
        for inst in guide.run_instructions:
            note = f" — {inst.notes}" if inst.notes else ""
            lines.append(
                f"- **{inst.category.capitalize()}** (`{inst.status}`, from `{inst.source}`): "
                f"`{inst.command}`{note}"
            )
    else:
        lines.append("No installation or run instructions were detected in repository files.")

    lines.extend(["", "## 5. How to Run Tests", ""])
    if guide.testing_instructions:
        for test in guide.testing_instructions:
            lines.append(
                f"- **{test.framework}** (`{test.status}`, from `{test.source}`): `{test.command}`"
            )
    else:
        lines.append("No test runner or test suite configuration was detected.")

    lines.extend(["", "## 6. Recommended Reading Order", ""])
    if guide.reading_order:
        for rec in guide.reading_order:
            lines.append(f"{rec.order}. `{rec.path}` — {rec.reason}")
    else:
        lines.append("No files available to recommend.")

    lines.extend(["", "## 7. Suggested First Contribution Steps", ""])
    for step in guide.first_contribution_steps:
        lines.append(f"- {step}")

    lines.extend(["", "## 8. Warnings & Analysis Limitations", ""])
    if guide.limitations:
        for lim in guide.limitations:
            lines.append(f"- {lim}")
    else:
        lines.append("- None reported.")

    return "\n".join(lines) + "\n"


class OnboardingGenerator:
    """Generates evidence-backed contributor onboarding guides."""

    def generate(
        self,
        repo_name: str,
        loaded_files: list[LoadedFile],
        all_file_paths: list[str] | None = None,
        llm: LLMProvider | None = None,
        use_llm: bool = False,
    ) -> OnboardingGuide:
        """Build an `OnboardingGuide` from repository files without executing any code."""
        paths = sorted(
            set(all_file_paths if all_file_paths is not None else [lf.path for lf in loaded_files])
        )
        arch = ArchitectureMapper().build_report(
            repo_name=repo_name,
            loaded_files=loaded_files,
            all_file_paths=paths,
            depth=3,
        )

        important_files = self._identify_important_files(loaded_files, paths, arch)
        run_instructions = self._detect_run_instructions(loaded_files, paths, arch)
        testing_instructions = self._detect_testing_instructions(loaded_files, paths, arch)
        reading_order = self._build_reading_order(important_files, paths)
        limitations = self._collect_limitations(
            loaded_files,
            paths,
            arch,
            testing_instructions,
        )

        overview = self._build_overview(repo_name, loaded_files, arch, llm=llm, use_llm=use_llm)
        structure_summary = self._build_structure_summary(arch, paths)
        first_steps = self._build_first_contribution_steps(
            paths,
            testing_instructions,
            reading_order,
        )

        return OnboardingGuide(
            repo_name=repo_name,
            overview=overview,
            structure_summary=structure_summary,
            directory_tree=arch.directory_tree,
            important_files=important_files,
            run_instructions=run_instructions,
            testing_instructions=testing_instructions,
            reading_order=reading_order,
            first_contribution_steps=first_steps,
            limitations=limitations,
        )

    @staticmethod
    def _identify_important_files(
        loaded_files: list[LoadedFile],
        paths: list[str],
        arch: ArchitectureReport,
    ) -> list[ImportantFile]:
        existing = set(paths)
        results: list[ImportantFile] = []
        seen: set[str] = set()

        def _add(path: str, purpose: str, why: str, priority: int) -> None:
            if path in existing and path not in seen:
                seen.add(path)
                results.append(
                    ImportantFile(
                        path=path,
                        purpose=purpose,
                        why_it_matters=why,
                        priority=priority,
                    )
                )

        for p in paths:
            low = Path(p).name.lower()
            if low.startswith("readme"):
                _add(p, "Project documentation", "Explains project goals and basic usage.", 1)
            elif low.startswith("contributing"):
                _add(
                    p,
                    "Contribution guide",
                    "Documents PR workflow, coding rules, and review expectations.",
                    1,
                )
            elif low == "license":
                _add(p, "License", "Defines legal terms for using and contributing code.", 2)

        for dep in arch.technologies.dependency_files:
            _add(
                dep,
                "Dependency / build manifest",
                "Declares project dependencies, scripts, and tooling.",
                2,
            )
        for unsup in arch.technologies.unsupported_files:
            _add(
                unsup,
                "Ecosystem manifest",
                "Project configuration file (not deeply parsed by OpenBag).",
                2,
            )

        for ep in arch.entry_points:
            ep_file = ep.target.split(" -> ")[0].split(" (")[0].strip()
            if ep_file in existing:
                _add(ep_file, "Application entry point", ep.evidence, 2)

        for p in paths:
            low = p.lower()
            if low.startswith(".github/workflows/") and low.endswith((".yml", ".yaml")):
                _add(p, "CI/CD workflow", "Shows automated checks run on pull requests.", 3)
            elif Path(low).name in {"dockerfile", "docker-compose.yml", "docker-compose.yaml"}:
                _add(p, "Container configuration", "Defines containerized build/run setup.", 3)
            elif Path(low).name == "makefile":
                _add(p, "Build automation", "Defines common project development targets.", 3)

        for mod in arch.important_modules:
            if mod.role in {"cli", "configuration", "storage", "api_route", "service"}:
                _add(mod.path, f"{mod.role.replace('_', ' ').title()} module", mod.reason, 3)
            elif mod.role == "test":
                _add(mod.path, "Test module", "Demonstrates expected behavior and test setup.", 4)

        results.sort(key=lambda f: (f.priority, f.path))
        return results[:15]

    @staticmethod
    def _detect_run_instructions(
        loaded_files: list[LoadedFile],
        paths: list[str],
        arch: ArchitectureReport,
    ) -> list[RunInstruction]:
        instructions: list[RunInstruction] = []
        seen_cmds: set[str] = set()
        file_map = {lf.path: lf for lf in loaded_files}

        def _add(category: str, command: str, source: str, status: str, notes: str = "") -> None:
            if command not in seen_cmds:
                seen_cmds.add(command)
                instructions.append(
                    RunInstruction(
                        category=category,
                        command=command,
                        source=source,
                        status=status,
                        notes=notes,
                    )
                )

        # 1. Documented commands from README / CONTRIBUTING
        install_kws = ("pip install", "npm install", "yarn", "pnpm", "uv ", "poetry install")
        run_kws = ("openbag", "uvicorn", "flask", "manage.py", "npm start", "npm run dev")
        for cmd, src in _extract_doc_commands(loaded_files):
            low = cmd.lower()
            if any(k in low for k in install_kws):
                _add("install", cmd, src, "documented")
            elif any(k in low for k in ("cp .env", "export ")):
                _add("configure", cmd, src, "documented")
            elif any(k in low for k in run_kws):
                _add("run", cmd, src, "documented")

        # 2. package.json scripts (documented in manifest)
        if "package.json" in file_map:
            try:
                pkg = json.loads(file_map["package.json"].content)
                scripts = pkg.get("scripts", {}) if isinstance(pkg, dict) else {}
                if isinstance(scripts, dict):
                    for key, cat in (("start", "run"), ("dev", "dev"), ("build", "build")):
                        if key in scripts:
                            _add(
                                cat,
                                f"npm run {key}",
                                "package.json",
                                "documented",
                                str(scripts[key]),
                            )
            except json.JSONDecodeError:
                pass

        # 3. Makefile targets
        if "Makefile" in file_map:
            targets = set(_MAKEFILE_TARGET_RE.findall(file_map["Makefile"].content))
            for key, cat in (("install", "install"), ("run", "run"), ("dev", "dev")):
                if key in targets:
                    _add(cat, f"make {key}", "Makefile", "documented")

        # 4. Inferred suggestions from pyproject.toml / requirements / Dockerfile
        if "pyproject.toml" in file_map and not any(i.category == "install" for i in instructions):
            if "Poetry" in arch.technologies.package_managers:
                _add("install", "poetry install", "pyproject.toml", "suggested")
            elif "uv" in arch.technologies.package_managers:
                _add("install", "uv sync", "pyproject.toml", "suggested")
            else:
                _add("install", "pip install -e .", "pyproject.toml", "suggested")

            try:
                data = tomllib.loads(file_map["pyproject.toml"].content)
                scripts = data.get("project", {}).get("scripts", {})
                if isinstance(scripts, dict):
                    for script_name in scripts:
                        _add("run", script_name, "pyproject.toml", "suggested", "Console script")
            except tomllib.TOMLDecodeError:
                pass
        elif "requirements.txt" in file_map and not any(
            i.category == "install" for i in instructions
        ):
            _add("install", "pip install -r requirements.txt", "requirements.txt", "suggested")

        if "Dockerfile" in paths:
            _add("run", "docker build -t app .", "Dockerfile", "suggested")

        return instructions[:10]

    @staticmethod
    def _detect_testing_instructions(
        loaded_files: list[LoadedFile],
        paths: list[str],
        arch: ArchitectureReport,
    ) -> list[TestingInstruction]:
        tests: list[TestingInstruction] = []
        seen: set[str] = set()
        file_map = {lf.path: lf for lf in loaded_files}

        def _add(framework: str, command: str, source: str, status: str) -> None:
            if command not in seen:
                seen.add(command)
                tests.append(
                    TestingInstruction(
                        framework=framework,
                        command=command,
                        source=source,
                        status=status,
                    )
                )

        # Documented in README / CONTRIBUTING
        for cmd, src in _extract_doc_commands(loaded_files):
            low = cmd.lower()
            if "pytest" in low:
                _add("pytest", cmd, src, "documented")
            elif "npm test" in low or "vitest" in low or "jest" in low:
                _add("JavaScript test runner", cmd, src, "documented")
            elif "cargo test" in low:
                _add("cargo test", cmd, src, "documented")
            elif "go test" in low:
                _add("go test", cmd, src, "documented")
            elif "mvn test" in low or "gradle test" in low:
                _add("JUnit", cmd, src, "documented")

        # Documented in package.json
        if "package.json" in file_map:
            try:
                pkg = json.loads(file_map["package.json"].content)
                scripts = pkg.get("scripts", {}) if isinstance(pkg, dict) else {}
                if isinstance(scripts, dict) and "test" in scripts:
                    test_cmd = str(scripts["test"])
                    if "vitest" in test_cmd:
                        fw = "Vitest"
                    elif "jest" in test_cmd:
                        fw = "Jest"
                    elif "mocha" in test_cmd:
                        fw = "Mocha"
                    else:
                        fw = "npm test"
                    _add(fw, "npm test", "package.json", "documented")
            except json.JSONDecodeError:
                pass

        # Inferred from pyproject.toml / tests/ directory / build files
        has_test_files = any(
            "tests/" in p.lower() or Path(p).name.lower().startswith("test_") for p in paths
        )
        has_python_deps = any(d.ecosystem == "python" for d in arch.technologies.dependencies)
        if "pyproject.toml" in file_map and not any(t.framework == "pytest" for t in tests):
            content_low = file_map["pyproject.toml"].content.lower()
            if "pytest" in content_low or has_test_files:
                _add("pytest", "pytest -v", "pyproject.toml", "suggested")
        elif has_test_files and has_python_deps:
            _add("pytest / unittest", "pytest -v", "tests/", "suggested")

        if "pom.xml" in file_map and not any(t.framework == "JUnit" for t in tests):
            _add("JUnit / Maven", "mvn test", "pom.xml", "suggested")
        if ("build.gradle" in file_map or "build.gradle.kts" in file_map) and not any(
            "gradle" in t.command for t in tests
        ):
            cmd = "./gradlew test" if "gradlew" in paths else "gradle test"
            _add("JUnit / Gradle", cmd, "build.gradle", "suggested")
        if "Cargo.toml" in paths and not any("cargo test" in t.command for t in tests):
            _add("cargo test", "cargo test", "Cargo.toml", "suggested")
        if "go.mod" in paths and not any("go test" in t.command for t in tests):
            _add("go test", "go test ./...", "go.mod", "suggested")

        return tests

    @staticmethod
    def _build_reading_order(
        important_files: list[ImportantFile],
        paths: list[str],
    ) -> list[ReadingRecommendation]:
        existing = set(paths)
        ordered: list[ReadingRecommendation] = []
        seen: set[str] = set()

        for item in important_files:
            if item.path not in existing or item.path in seen:
                continue
            seen.add(item.path)
            ordered.append(
                ReadingRecommendation(
                    order=len(ordered) + 1,
                    path=item.path,
                    reason=f"{item.purpose}: {item.why_it_matters}",
                )
            )
            if len(ordered) >= 8:
                break
        return ordered

    @staticmethod
    def _collect_limitations(
        loaded_files: list[LoadedFile],
        paths: list[str],
        arch: ArchitectureReport,
        testing_instructions: list[TestingInstruction],
    ) -> list[str]:
        limitations = list(arch.limitations)
        names_lower = {Path(p).name.lower() for p in paths}
        if not any(n.startswith("readme") for n in names_lower):
            limitations.append("No README file was found in this repository.")
        if not any(n.startswith("contributing") for n in names_lower):
            limitations.append("No CONTRIBUTING guide was found.")
        if not testing_instructions:
            limitations.append("No test directory or automated test configuration was detected.")
        if not loaded_files:
            limitations.append("Repository contains no readable source or documentation files.")
        return limitations

    @staticmethod
    def _build_structure_summary(arch: ArchitectureReport, paths: list[str]) -> str:
        top_dirs = sorted({Path(p).parts[0] for p in paths if len(Path(p).parts) > 1})
        ep_text = (
            ", ".join(ep.target for ep in arch.entry_points[:3])
            if arch.entry_points
            else "none explicitly detected"
        )
        return (
            f"The repository organizes files across top-level directories: "
            f"{', '.join(top_dirs) or '(root files only)'}. "
            f"Detected entry point(s): {ep_text}. "
            f"Package managers: {', '.join(arch.technologies.package_managers) or 'none detected'}."
        )

    @staticmethod
    def _build_overview(
        repo_name: str,
        loaded_files: list[LoadedFile],
        arch: ArchitectureReport,
        llm: LLMProvider | None = None,
        use_llm: bool = False,
    ) -> str:
        readme_desc = _extract_readme_summary(loaded_files)
        langs = ", ".join(arch.technologies.languages.keys()) or "unknown languages"
        fws = (
            ", ".join(fw.name for fw in arch.technologies.frameworks)
            or "no major frameworks detected"
        )
        base_overview = f"`{repo_name}` is a project using {langs} ({fws}). " + (
            f"From README: {readme_desc}" if readme_desc else "No README summary was available."
        )

        if use_llm and llm is not None and loaded_files:
            prompt = (
                f"Repository: {repo_name}\n"
                f"Base facts: {base_overview}\n"
                f"Entry points: {[ep.target for ep in arch.entry_points]}\n"
                f"Key modules: {[m.path for m in arch.important_modules[:8]]}\n\n"
                "Write a friendly 2-3 sentence beginner overview using ONLY the facts above."
            )
            try:
                return llm.generate(
                    prompt,
                    system_prompt=(
                        "You are OpenBag. Summarize repository facts concisely "
                        "without inventing files or commands."
                    ),
                )
            except LLMError:
                pass
        return base_overview

    @staticmethod
    def _build_first_contribution_steps(
        paths: list[str],
        testing_instructions: list[TestingInstruction],
        reading_order: list[ReadingRecommendation],
    ) -> list[str]:
        steps: list[str] = []
        if reading_order:
            first_files = ", ".join(f"`{r.path}`" for r in reading_order[:3])
            steps.append(f"Start by reading {first_files} to understand project goals and setup.")
        if testing_instructions:
            cmd = testing_instructions[0].command
            steps.append(f"Run the test suite (`{cmd}`) to verify your local setup.")
        else:
            steps.append("Check how the project is tested before making code changes.")
        steps.append(
            "Run `openbag issues --level beginner` or `openbag recommend` to find starter issues."
        )
        return steps
