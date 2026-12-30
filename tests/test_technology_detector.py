"""Tests for Issue #5 dependency, framework, package manager, and build tool detection."""

from __future__ import annotations

from pathlib import Path

from git import Repo
from typer.testing import CliRunner

from openbag.intelligence import RepositoryAnalyzer, TechnologyDetector
from openbag.main import app
from openbag.repository import LoadedFile


def _lf(path: str, content: str, language: str = "unknown") -> LoadedFile:
    return LoadedFile(
        path=path,
        content=content,
        language=language,
        size=len(content),
        line_count=len(content.splitlines()),
    )


def test_python_requirements_pyproject_pipfile_and_setup_parsing() -> None:
    """Detects Python dependencies, frameworks, package managers, and build tools."""
    files = [
        _lf(
            "requirements.txt",
            "# core deps\nfastapi>=0.110.0\npydantic==2.7.0\nfastapi>=0.110.0\n-e .\n",
            "text",
        ),
        _lf("requirements-dev.txt", "pytest>=8.0.0\n", "text"),
        _lf(
            "pyproject.toml",
            '[build-system]\nbuild-backend = "setuptools.build_meta"\n\n'
            '[project]\nname = "demo"\ndependencies = ["sqlalchemy>=2.0", "numpy"]\n'
            '[project.optional-dependencies]\ndev = ["ruff"]\n'
            "[tool.uv]\n",
            "toml",
        ),
        _lf("Pipfile", '[packages]\ncelery = "*"\n[dev-packages]\nflask = ">=3.0"\n', "toml"),
        _lf(
            "setup.py",
            'raise RuntimeError("must not execute")\n'
            'setup(name="x", install_requires=["pandas>=2.0"])\n',
            "python",
        ),
    ]
    summary = TechnologyDetector().detect(
        "demo/py",
        files,
        all_file_paths=[f.path for f in files] + ["uv.lock"],
    )

    dep_names = {d.name.lower() for d in summary.dependencies}
    assert {"fastapi", "pydantic", "sqlalchemy", "numpy", "celery", "pandas", "pytest"} <= dep_names
    # Duplicate fastapi collapsed to 1
    assert sum(1 for d in summary.dependencies if d.name.lower() == "fastapi") == 1

    fw_names = {fw.name for fw in summary.frameworks}
    assert {"FastAPI", "Pydantic", "SQLAlchemy", "NumPy", "Celery", "Pandas", "Flask"} <= fw_names
    assert "pip" in summary.package_managers
    assert "uv" in summary.package_managers
    assert "Pipenv" in summary.package_managers
    assert "setuptools" in summary.build_tools


def test_nodejs_package_json_and_lockfile_detection() -> None:
    """Detects Node.js dependencies, frameworks, and npm/Yarn/pnpm from lockfiles."""
    pkg = _lf(
        "package.json",
        '{"dependencies": {"react": "^18.2.0", "next": "14.1.0"}, '
        '"devDependencies": {"typescript": "^5.4.0", "vite": "^5.0.0"}}',
        "json",
    )
    detector = TechnologyDetector()

    npm_summary = detector.detect("demo/node", [pkg], ["package.json", "package-lock.json"])
    assert "npm" in npm_summary.package_managers
    assert {"React", "Next.js", "TypeScript", "Vite"} <= {fw.name for fw in npm_summary.frameworks}
    assert any(d.name == "typescript" and d.dev is True for d in npm_summary.dependencies)

    yarn_summary = detector.detect("demo/node", [pkg], ["package.json", "yarn.lock"])
    assert "Yarn" in yarn_summary.package_managers

    pnpm_summary = detector.detect("demo/node", [pkg], ["package.json", "pnpm-lock.yaml"])
    assert "pnpm" in pnpm_summary.package_managers


def test_java_maven_and_gradle_detection() -> None:
    """Detects Maven and Gradle dependencies, Spring Boot, Hibernate, and JUnit."""
    pom = _lf(
        "pom.xml",
        '<project xmlns="http://maven.apache.org/POM/4.0.0">\n'
        "  <dependencies>\n"
        "    <dependency>\n"
        "      <groupId>org.springframework.boot</groupId>\n"
        "      <artifactId>spring-boot-starter-web</artifactId>\n"
        "      <version>3.2.0</version>\n"
        "    </dependency>\n"
        "    <dependency>\n"
        "      <groupId>org.junit.jupiter</groupId>\n"
        "      <artifactId>junit-jupiter</artifactId>\n"
        "      <scope>test</scope>\n"
        "    </dependency>\n"
        "  </dependencies>\n"
        "</project>",
        "unknown",
    )
    gradle = _lf(
        "build.gradle",
        "dependencies {\n    implementation 'org.hibernate.orm:hibernate-core:6.4.0.Final'\n}\n",
        "unknown",
    )
    summary = TechnologyDetector().detect("demo/java", [pom, gradle])

    assert "Maven" in summary.package_managers
    assert "Gradle" in summary.package_managers
    assert {"Spring Boot", "Hibernate", "JUnit"} <= {fw.name for fw in summary.frameworks}
    assert any(
        d.name == "org.springframework.boot:spring-boot-starter-web" and d.version == "3.2.0"
        for d in summary.dependencies
    )


def test_invalid_empty_and_unsupported_files_handled_gracefully() -> None:
    """Malformed manifests emit warnings without blocking valid files or unsupported ones."""
    files = [
        _lf("package.json", "{bad-json", "json"),
        _lf("pyproject.toml", "[broken", "toml"),
        _lf("pom.xml", "<project><broken>", "unknown"),
        _lf("requirements.txt", "flask>=3.0\n", "text"),
        _lf("requirements-dev.txt", "", "text"),
    ]
    summary = TechnologyDetector().detect(
        "demo/mixed",
        files,
        all_file_paths=[f.path for f in files] + ["Cargo.toml", "go.mod"],
    )

    assert len(summary.warnings) == 3
    assert any(d.name == "flask" for d in summary.dependencies)
    assert summary.unsupported_files == ["Cargo.toml", "go.mod"]


def test_local_repo_analysis_and_cli_technologies_command(tmp_path: Path) -> None:
    """RepositoryAnalyzer and `openbag technologies` work on local repos with/without manifests."""
    runner = CliRunner()

    # Repo with no dependency files
    empty_repo = tmp_path / "empty_repo"
    empty_repo.mkdir()
    r1 = Repo.init(empty_repo)
    (empty_repo / "notes.md").write_text("# Notes\n", encoding="utf-8")
    r1.index.add(["notes.md"])

    empty_result = runner.invoke(app, ["technologies", str(empty_repo)])
    assert empty_result.exit_code == 0
    assert "No Dependency Files" in empty_result.stdout

    # Repo with Python + Node manifests
    app_repo = tmp_path / "app_repo"
    app_repo.mkdir()
    r2 = Repo.init(app_repo)
    (app_repo / "requirements.txt").write_text("fastapi>=0.110.0\n", encoding="utf-8")
    (app_repo / "package.json").write_text('{"dependencies": {"react": "^18.0.0"}}', "utf-8")
    (app_repo / "yarn.lock").write_text("# lock\n", encoding="utf-8")
    r2.index.add(["requirements.txt", "package.json", "yarn.lock"])

    tech_result = runner.invoke(app, ["technologies", str(app_repo)])
    assert tech_result.exit_code == 0
    assert "Technology Summary" in tech_result.stdout
    assert "FastAPI" in tech_result.stdout
    assert "React" in tech_result.stdout
    assert "Yarn" in tech_result.stdout

    direct = RepositoryAnalyzer.analyze_technologies(
        "app_repo",
        [_lf("requirements.txt", "fastapi>=0.110.0\n", "text")],
    )
    assert direct.frameworks[0].name == "FastAPI"
