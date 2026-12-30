"""Integration tests verifying OpenBag offline resilience without external services."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from openbag.config import DeveloperProfile, DifficultyLevel, OpenBagSettings
from openbag.github import GitHubIssue, GitHubServiceError, load_local_git_repository
from openbag.intelligence import (
    ArchitectureMapper,
    IssueClassifier,
    OnboardingGenerator,
    TechnologyDetector,
)
from openbag.llm import LLMError, OllamaClient
from openbag.rag import RAGPipeline, RepositoryRetriever
from openbag.recommendations import RecommendationEngine
from openbag.repository import load_local_repository_files
from openbag.vectorstore import ChromaVectorStore

from .conftest import DeterministicEmbedder

pytestmark = pytest.mark.integration


def test_offline_analysis_architecture_tech_onboarding_and_heuristics(
    py_git_repo: Path,
    js_git_repo: Path,
    isolated_openbag_env: Path,
) -> None:
    """All local static intelligence and heuristic features work when Ollama/GitHub are offline."""
    # Python repo offline analysis
    py_meta = load_local_git_repository(py_git_repo)
    py_files = load_local_repository_files(py_git_repo)
    py_paths = [f.path for f in py_files]

    tech = TechnologyDetector().detect(py_meta.full_name, py_files, all_file_paths=py_paths)
    assert any(fw.name == "FastAPI" for fw in tech.frameworks)
    assert "pip" in tech.package_managers

    arch = ArchitectureMapper().build_report(py_meta.full_name, py_files, all_file_paths=py_paths)
    assert "src/main.py" in {ep.target for ep in arch.entry_points}
    assert arch.mermaid_diagram.startswith("flowchart TD")

    guide = OnboardingGenerator().generate(py_meta.full_name, py_files, all_file_paths=py_paths)
    assert any(r.command == "pip install -e ." for r in guide.run_instructions)
    assert any(t.command == "pytest -v" for t in guide.testing_instructions)

    # JS repo offline analysis
    js_meta = load_local_git_repository(js_git_repo)
    js_files = load_local_repository_files(js_git_repo)
    js_tech = TechnologyDetector().detect(
        js_meta.full_name,
        js_files,
        all_file_paths=[f.path for f in js_files] + ["package-lock.json"],
    )
    assert any(fw.name == "React" for fw in js_tech.frameworks)
    assert "npm" in js_tech.package_managers

    # Offline Ollama & empty vector DB produce clear, safe messages
    offline_ollama = OllamaClient(
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda req: (_ for _ in ()).throw(httpx.ConnectError("refused", request=req))
            )
        )
    )
    with pytest.raises(LLMError, match="Cannot connect to Ollama"):
        offline_ollama.generate("hello")

    empty_store = ChromaVectorStore(persist_dir=isolated_openbag_env / "empty_chroma")
    pipeline = RAGPipeline(
        retriever=RepositoryRetriever(embedder=DeterministicEmbedder(), vector_store=empty_store)
    )
    empty_ans = pipeline.answer_question("py_repo", "Where is auth?", llm=offline_ollama)
    assert "not been indexed yet" in empty_ans.answer

    # Heuristic issue classification + recommendation work offline
    classifier = IssueClassifier(pipeline=pipeline, llm=offline_ollama)
    issue = GitHubIssue(
        number=1,
        title="Fix validation bug in config",
        body="Check AppConfig timeout validation.",
        labels=["good first issue"],
    )
    analysis = classifier.classify_issue("py_repo", issue)
    assert analysis.difficulty == DifficultyLevel.BEGINNER

    profile = DeveloperProfile(languages=["Python"], experience=DifficultyLevel.BEGINNER)
    recs = RecommendationEngine(profile=profile).recommend([analysis], repo_language="Python")
    assert len(recs) == 1
    assert recs[0].issue_number == 1

    # No GitHub token in settings is valid and safe
    cfg = OpenBagSettings(_env_file=None)
    assert cfg.github_token is None
    assert GitHubServiceError("offline")
