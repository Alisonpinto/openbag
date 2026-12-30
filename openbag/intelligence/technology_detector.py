"""Dependency, framework, package manager, and build tool detection."""

from __future__ import annotations

import ast
import configparser
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import tomllib
from pydantic import BaseModel, Field

from openbag.repository.loader import LoadedFile

_REQ_LINE_RE = re.compile(r"^([A-Za-z0-9_.\-]+)(?:\[[^\]]+\])?\s*(.*)$")
_GRADLE_DEP_RE = re.compile(
    r"""(?:implementation|api|compileOnly|runtimeOnly|testImplementation|testRuntimeOnly|annotationProcessor)\s*\(?\s*['"]([^:'"]+):([^:'"]+)(?::([^'"]+))?['"]\s*\)?"""
)

_PYTHON_FRAMEWORKS: dict[str, str] = {
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "sqlalchemy": "SQLAlchemy",
    "pydantic": "Pydantic",
    "numpy": "NumPy",
    "pandas": "Pandas",
    "torch": "PyTorch",
    "tensorflow": "TensorFlow",
    "celery": "Celery",
}

_NODE_FRAMEWORKS: dict[str, str] = {
    "react": "React",
    "next": "Next.js",
    "vue": "Vue",
    "@angular/core": "Angular",
    "express": "Express",
    "@nestjs/core": "NestJS",
    "svelte": "Svelte",
    "vite": "Vite",
    "typescript": "TypeScript",
}

_UNSUPPORTED_MANIFESTS = frozenset(
    {
        "cargo.toml",
        "go.mod",
        "gemfile",
        "composer.json",
        "mix.exs",
        "pubspec.yaml",
    }
)


class Dependency(BaseModel):
    """A parsed project dependency declaration."""

    name: str
    version: str | None = None
    ecosystem: str
    source: str
    dev: bool = False


class Technology(BaseModel):
    """A detected framework, runtime, or major library."""

    name: str
    ecosystem: str
    source: str
    confidence: str = "high"
    evidence: str


class TechnologySummary(BaseModel):
    """Aggregated technology, dependency, and tooling summary for a repository."""

    repo_name: str
    languages: dict[str, int] = Field(default_factory=dict)
    frameworks: list[Technology] = Field(default_factory=list)
    dependencies: list[Dependency] = Field(default_factory=list)
    package_managers: list[str] = Field(default_factory=list)
    build_tools: list[str] = Field(default_factory=list)
    dependency_files: list[str] = Field(default_factory=list)
    unsupported_files: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def _norm_py_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).strip().lower()


def _parse_req_spec(raw_spec: str) -> tuple[str, str | None] | None:
    cleaned = raw_spec.split("#", 1)[0].split(";", 1)[0].strip()
    if not cleaned or cleaned.startswith(("-", "git+", "http://", "https://")):
        return None
    match = _REQ_LINE_RE.match(cleaned)
    if not match:
        return None
    name = match.group(1)
    version = match.group(2).strip() or None
    return name, version


class TechnologyDetector:
    """Detects languages, dependencies, frameworks, package managers, and build tools."""

    def detect(
        self,
        repo_name: str,
        loaded_files: list[LoadedFile],
        all_file_paths: list[str] | None = None,
    ) -> TechnologySummary:
        """Analyse repository files without executing any repository code."""
        languages = dict(
            Counter(f.language for f in loaded_files if f.language != "unknown").most_common()
        )
        file_map = {f.path: f for f in loaded_files}
        paths = sorted(set(all_file_paths or list(file_map.keys())))

        dependencies: list[Dependency] = []
        package_managers: set[str] = set()
        build_tools: set[str] = set()
        dependency_files: list[str] = []
        unsupported_files: list[str] = []
        warnings: list[str] = []

        for path in paths:
            name_lower = Path(path).name.lower()

            if name_lower in _UNSUPPORTED_MANIFESTS:
                unsupported_files.append(path)
                continue

            # Lockfile & wrapper detection by path only (never load huge lockfiles)
            if name_lower == "package-lock.json":
                package_managers.add("npm")
                dependency_files.append(path)
                continue
            if name_lower == "yarn.lock":
                package_managers.add("Yarn")
                dependency_files.append(path)
                continue
            if name_lower == "pnpm-lock.yaml":
                package_managers.add("pnpm")
                dependency_files.append(path)
                continue
            if name_lower == "poetry.lock":
                package_managers.add("Poetry")
                dependency_files.append(path)
                continue
            if name_lower == "uv.lock":
                package_managers.add("uv")
                dependency_files.append(path)
                continue
            if name_lower == "pipfile.lock":
                package_managers.add("Pipenv")
                dependency_files.append(path)
                continue
            if name_lower in {"gradlew", "gradlew.bat"}:
                build_tools.add("Gradle")
                continue
            if name_lower in {"mvnw", "mvnw.cmd"}:
                build_tools.add("Maven")
                continue
            if name_lower == "tsconfig.json":
                build_tools.add("TypeScript")
                continue

            loaded = file_map.get(path)
            if loaded is None:
                continue

            if name_lower in {"requirements.txt", "requirements-dev.txt"} or (
                "requirements" in path.lower() and name_lower.endswith(".txt")
            ):
                dependency_files.append(path)
                package_managers.add("pip")
                is_dev = "dev" in name_lower
                dependencies.extend(self._parse_requirements(loaded, dev=is_dev))
            elif name_lower == "pyproject.toml":
                dependency_files.append(path)
                deps, pms, bts, warn = self._parse_pyproject(loaded)
                dependencies.extend(deps)
                package_managers.update(pms)
                build_tools.update(bts)
                if warn:
                    warnings.append(warn)
            elif name_lower == "pipfile":
                dependency_files.append(path)
                package_managers.add("Pipenv")
                deps, warn = self._parse_pipfile(loaded)
                dependencies.extend(deps)
                if warn:
                    warnings.append(warn)
            elif name_lower == "setup.cfg":
                dependency_files.append(path)
                package_managers.add("setuptools")
                build_tools.add("setuptools")
                deps, warn = self._parse_setup_cfg(loaded)
                dependencies.extend(deps)
                if warn:
                    warnings.append(warn)
            elif name_lower == "setup.py":
                dependency_files.append(path)
                package_managers.add("setuptools")
                build_tools.add("setuptools")
                deps, warn = self._parse_setup_py_ast(loaded)
                dependencies.extend(deps)
                if warn:
                    warnings.append(warn)
            elif name_lower == "package.json":
                dependency_files.append(path)
                deps, pms, bts, warn = self._parse_package_json(loaded)
                dependencies.extend(deps)
                package_managers.update(pms)
                build_tools.update(bts)
                if warn:
                    warnings.append(warn)
            elif name_lower == "pom.xml":
                dependency_files.append(path)
                package_managers.add("Maven")
                build_tools.add("Maven")
                deps, warn = self._parse_pom_xml(loaded)
                dependencies.extend(deps)
                if warn:
                    warnings.append(warn)
            elif name_lower in {"build.gradle", "build.gradle.kts"}:
                dependency_files.append(path)
                package_managers.add("Gradle")
                build_tools.add("Gradle")
                dependencies.extend(self._parse_gradle(loaded))

        deduped_deps = self._deduplicate_dependencies(dependencies)
        frameworks = self._detect_frameworks(deduped_deps, paths)

        return TechnologySummary(
            repo_name=repo_name,
            languages=languages,
            frameworks=frameworks,
            dependencies=deduped_deps,
            package_managers=sorted(package_managers),
            build_tools=sorted(build_tools),
            dependency_files=sorted(set(dependency_files)),
            unsupported_files=sorted(set(unsupported_files)),
            warnings=warnings,
        )

    @staticmethod
    def _parse_requirements(loaded: LoadedFile, dev: bool = False) -> list[Dependency]:
        deps: list[Dependency] = []
        for line in loaded.content.splitlines():
            parsed = _parse_req_spec(line)
            if parsed:
                name, version = parsed
                deps.append(
                    Dependency(
                        name=name,
                        version=version,
                        ecosystem="python",
                        source=loaded.path,
                        dev=dev,
                    )
                )
        return deps

    @staticmethod
    def _parse_pyproject(
        loaded: LoadedFile,
    ) -> tuple[list[Dependency], set[str], set[str], str | None]:
        deps: list[Dependency] = []
        pms: set[str] = set()
        bts: set[str] = set()
        try:
            data = tomllib.loads(loaded.content)
        except tomllib.TOMLDecodeError as exc:
            return [], pms, bts, f"Malformed TOML in {loaded.path}: {exc}"

        project = data.get("project", {})
        if isinstance(project, dict):
            for spec in project.get("dependencies", []) or []:
                if isinstance(spec, str):
                    parsed = _parse_req_spec(spec)
                    if parsed:
                        deps.append(
                            Dependency(
                                name=parsed[0],
                                version=parsed[1],
                                ecosystem="python",
                                source=loaded.path,
                            )
                        )
            opt_deps = project.get("optional-dependencies", {})
            if isinstance(opt_deps, dict):
                for group, specs in opt_deps.items():
                    if not isinstance(specs, list):
                        continue
                    is_dev = any(tok in str(group).lower() for tok in ("dev", "test", "lint"))
                    for spec in specs:
                        if isinstance(spec, str):
                            parsed = _parse_req_spec(spec)
                            if parsed:
                                deps.append(
                                    Dependency(
                                        name=parsed[0],
                                        version=parsed[1],
                                        ecosystem="python",
                                        source=loaded.path,
                                        dev=is_dev,
                                    )
                                )

        build_sys = data.get("build-system", {})
        if isinstance(build_sys, dict):
            backend = str(build_sys.get("build-backend", "")).lower()
            if "setuptools" in backend:
                bts.add("setuptools")
            elif "poetry" in backend:
                bts.add("Poetry")
                pms.add("Poetry")
            elif "hatch" in backend:
                bts.add("Hatchling")
            elif "flit" in backend:
                bts.add("Flit")

        tool = data.get("tool", {})
        if isinstance(tool, dict):
            if "poetry" in tool:
                pms.add("Poetry")
                poetry_deps = tool["poetry"].get("dependencies", {})
                if isinstance(poetry_deps, dict):
                    for name, ver in poetry_deps.items():
                        if str(name).lower() == "python":
                            continue
                        version = ver if isinstance(ver, str) else None
                        deps.append(
                            Dependency(
                                name=str(name),
                                version=version,
                                ecosystem="python",
                                source=loaded.path,
                            )
                        )
            if "uv" in tool:
                pms.add("uv")

        if deps and not pms:
            pms.add("pip")
        return deps, pms, bts, None

    @staticmethod
    def _parse_pipfile(loaded: LoadedFile) -> tuple[list[Dependency], str | None]:
        deps: list[Dependency] = []
        try:
            data = tomllib.loads(loaded.content)
        except tomllib.TOMLDecodeError as exc:
            return [], f"Malformed Pipfile in {loaded.path}: {exc}"

        for section, is_dev in (("packages", False), ("dev-packages", True)):
            block = data.get(section, {})
            if isinstance(block, dict):
                for name, ver in block.items():
                    version = None if ver == "*" else (ver if isinstance(ver, str) else None)
                    deps.append(
                        Dependency(
                            name=str(name),
                            version=version,
                            ecosystem="python",
                            source=loaded.path,
                            dev=is_dev,
                        )
                    )
        return deps, None

    @staticmethod
    def _parse_setup_cfg(loaded: LoadedFile) -> tuple[list[Dependency], str | None]:
        parser = configparser.ConfigParser()
        try:
            parser.read_string(loaded.content)
        except configparser.Error as exc:
            return [], f"Malformed setup.cfg in {loaded.path}: {exc}"

        deps: list[Dependency] = []
        raw = parser.get("options", "install_requires", fallback="")
        for line in raw.splitlines():
            parsed = _parse_req_spec(line)
            if parsed:
                deps.append(
                    Dependency(
                        name=parsed[0],
                        version=parsed[1],
                        ecosystem="python",
                        source=loaded.path,
                    )
                )
        return deps, None

    @staticmethod
    def _parse_setup_py_ast(loaded: LoadedFile) -> tuple[list[Dependency], str | None]:
        """Safely inspect static `install_requires` lists in setup.py without executing code."""
        try:
            tree = ast.parse(loaded.content)
        except SyntaxError as exc:
            return [], f"Syntax error in {loaded.path}: {exc}"

        deps: list[Dependency] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.keyword) and node.arg == "install_requires":
                try:
                    values = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    continue
                if isinstance(values, (list, tuple)):
                    for spec in values:
                        if isinstance(spec, str):
                            parsed = _parse_req_spec(spec)
                            if parsed:
                                deps.append(
                                    Dependency(
                                        name=parsed[0],
                                        version=parsed[1],
                                        ecosystem="python",
                                        source=loaded.path,
                                    )
                                )
        return deps, None

    @staticmethod
    def _parse_package_json(
        loaded: LoadedFile,
    ) -> tuple[list[Dependency], set[str], set[str], str | None]:
        deps: list[Dependency] = []
        pms: set[str] = set()
        bts: set[str] = set()
        try:
            data = json.loads(loaded.content)
        except json.JSONDecodeError as exc:
            return [], pms, bts, f"Malformed JSON in {loaded.path}: {exc}"

        if not isinstance(data, dict):
            return [], pms, bts, f"Unexpected JSON structure in {loaded.path}."

        pkg_mgr = str(data.get("packageManager", "")).lower()
        if pkg_mgr.startswith("pnpm"):
            pms.add("pnpm")
        elif pkg_mgr.startswith("yarn"):
            pms.add("Yarn")
        elif pkg_mgr.startswith("npm"):
            pms.add("npm")

        for field, is_dev in (("dependencies", False), ("devDependencies", True)):
            block = data.get(field, {})
            if isinstance(block, dict):
                for name, ver in block.items():
                    dep_name = str(name)
                    deps.append(
                        Dependency(
                            name=dep_name,
                            version=str(ver) if ver else None,
                            ecosystem="nodejs",
                            source=loaded.path,
                            dev=is_dev,
                        )
                    )
                    if dep_name == "vite":
                        bts.add("Vite")
                    elif dep_name == "webpack":
                        bts.add("Webpack")
                    elif dep_name == "typescript":
                        bts.add("TypeScript")

        return deps, pms, bts, None

    @staticmethod
    def _parse_pom_xml(loaded: LoadedFile) -> tuple[list[Dependency], str | None]:
        if not loaded.content.strip():
            return [], None
        try:
            root = ET.fromstring(loaded.content)
        except ET.ParseError as exc:
            return [], f"Malformed XML in {loaded.path}: {exc}"

        deps: list[Dependency] = []
        for dep_el in root.iter():
            if not dep_el.tag.endswith("dependency"):
                continue
            group_id = ""
            artifact_id = ""
            version: str | None = None
            scope = ""
            for child in dep_el:
                tag = child.tag.split("}", 1)[-1]
                text = (child.text or "").strip()
                if tag == "groupId":
                    group_id = text
                elif tag == "artifactId":
                    artifact_id = text
                elif tag == "version" and text:
                    version = text
                elif tag == "scope":
                    scope = text.lower()
            if artifact_id:
                coord = f"{group_id}:{artifact_id}" if group_id else artifact_id
                deps.append(
                    Dependency(
                        name=coord,
                        version=version,
                        ecosystem="java",
                        source=loaded.path,
                        dev=scope == "test",
                    )
                )
        return deps, None

    @staticmethod
    def _parse_gradle(loaded: LoadedFile) -> list[Dependency]:
        deps: list[Dependency] = []
        for match in _GRADLE_DEP_RE.finditer(loaded.content):
            group_id, artifact_id, version = match.group(1), match.group(2), match.group(3)
            is_dev = "test" in match.group(0).split("(")[0].lower()
            deps.append(
                Dependency(
                    name=f"{group_id}:{artifact_id}",
                    version=version,
                    ecosystem="java",
                    source=loaded.path,
                    dev=is_dev,
                )
            )
        return deps

    @staticmethod
    def _deduplicate_dependencies(dependencies: list[Dependency]) -> list[Dependency]:
        seen: dict[tuple[str, str], Dependency] = {}
        for dep in dependencies:
            norm = _norm_py_name(dep.name) if dep.ecosystem == "python" else dep.name.lower()
            key = (norm, dep.ecosystem)
            existing = seen.get(key)
            if existing is None or (existing.version is None and dep.version is not None):
                seen[key] = dep
        return sorted(seen.values(), key=lambda d: (d.ecosystem, d.name.lower()))

    @staticmethod
    def _detect_frameworks(
        dependencies: list[Dependency],
        paths: list[str],
    ) -> list[Technology]:
        found: dict[tuple[str, str], Technology] = {}

        for dep in dependencies:
            if dep.ecosystem == "python":
                norm = _norm_py_name(dep.name)
                if norm in _PYTHON_FRAMEWORKS:
                    label = _PYTHON_FRAMEWORKS[norm]
                    found[(label, "python")] = Technology(
                        name=label,
                        ecosystem="python",
                        source=dep.source,
                        confidence="high",
                        evidence=f"Declared dependency '{dep.name}'",
                    )
            elif dep.ecosystem == "nodejs":
                low = dep.name.lower()
                if low in _NODE_FRAMEWORKS:
                    label = _NODE_FRAMEWORKS[low]
                    found[(label, "nodejs")] = Technology(
                        name=label,
                        ecosystem="nodejs",
                        source=dep.source,
                        confidence="high",
                        evidence=f"Declared dependency '{dep.name}'",
                    )
            elif dep.ecosystem == "java":
                low = dep.name.lower()
                if "spring-boot" in low:
                    found[("Spring Boot", "java")] = Technology(
                        name="Spring Boot",
                        ecosystem="java",
                        source=dep.source,
                        confidence="high",
                        evidence=f"Declared dependency '{dep.name}'",
                    )
                elif "spring-" in low:
                    found[("Spring Framework", "java")] = Technology(
                        name="Spring Framework",
                        ecosystem="java",
                        source=dep.source,
                        confidence="high",
                        evidence=f"Declared dependency '{dep.name}'",
                    )
                if "hibernate" in low:
                    found[("Hibernate", "java")] = Technology(
                        name="Hibernate",
                        ecosystem="java",
                        source=dep.source,
                        confidence="high",
                        evidence=f"Declared dependency '{dep.name}'",
                    )
                if "junit" in low:
                    found[("JUnit", "java")] = Technology(
                        name="JUnit",
                        ecosystem="java",
                        source=dep.source,
                        confidence="high",
                        evidence=f"Declared dependency '{dep.name}'",
                    )

        for path in paths:
            name_lower = Path(path).name.lower()
            if name_lower.startswith("next.config.") and ("Next.js", "nodejs") not in found:
                found[("Next.js", "nodejs")] = Technology(
                    name="Next.js",
                    ecosystem="nodejs",
                    source=path,
                    confidence="medium",
                    evidence=f"Configuration file '{path}'",
                )
            elif name_lower.startswith("vite.config.") and ("Vite", "nodejs") not in found:
                found[("Vite", "nodejs")] = Technology(
                    name="Vite",
                    ecosystem="nodejs",
                    source=path,
                    confidence="medium",
                    evidence=f"Configuration file '{path}'",
                )

        return sorted(found.values(), key=lambda t: (t.ecosystem, t.name.lower()))
