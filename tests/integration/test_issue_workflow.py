"""Integration tests for the full developer contribution discovery journey."""

from __future__ import annotations

from pathlib import Path

import pytest

from openbag.config import DifficultyLevel
from openbag.github import GitHubIssue, GitHubServiceError, RepositoryMetadata
from openbag.intelligence import ContributionWorkflow
from openbag.llm import LLMError
from openbag.rag import RAGPipeline, RepositoryRetriever
from openbag.vectorstore import ChromaVectorStore

from .conftest import DeterministicEmbedder

pytestmark = pytest.mark.integration


def test_complete_contribution_journey_with_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
    py_git_repo: Path,
    isolated_openbag_env: Path,
) -> None:
    """Tests profile -> repo discovery -> issue filtering -> ranking -> guidance end-to-end."""

    class _OfflineLLM:
        def generate(self, prompt: str, system_prompt: str | None = None) -> str:
            raise LLMError("Ollama offline")

    monkeypatch.setattr(
        "openbag.intelligence.contribution_workflow.search_github_repositories",
        lambda languages=None, limit=3: [
            RepositoryMetadata(
                full_name="demo/py_repo",
                language="Python",
                stars=25,
                github_slug="demo/py_repo",
            )
        ],
    )
    monkeypatch.setattr(
        "openbag.intelligence.contribution_workflow.fetch_open_issues",
        lambda slug, limit=10: [
            GitHubIssue(number=1, title="Ignored PR", body="PR", is_pull_request=True),
            GitHubIssue(number=2, title="Closed", body="Done", state="closed"),
            GitHubIssue(number=3, title="Empty", body="   ", labels=[]),
            GitHubIssue(
                number=42,
                title="Fix verify_token validation",
                body="Update verify_token in src/auth.py and add tests.",
                labels=["good first issue"],
                url="https://github.com/demo/py_repo/issues/42",
            ),
            GitHubIssue(
                number=99,
                title="Rewrite distributed consensus",
                body="Deep architecture refactor across modules.",
                labels=["architecture", "hard"],
            ),
        ],
    )
    monkeypatch.setattr(
        "openbag.intelligence.contribution_workflow.fetch_issue_detail",
        lambda slug, num: GitHubIssue(
            number=num,
            title="Fix verify_token validation",
            body="Update verify_token in src/auth.py and add tests.",
            labels=["good first issue"],
            url="https://github.com/demo/py_repo/issues/42",
        ),
    )

    pipeline = RAGPipeline(
        retriever=RepositoryRetriever(
            embedder=DeterministicEmbedder(),
            vector_store=ChromaVectorStore(persist_dir=isolated_openbag_env / "chroma"),
        )
    )
    workflow = ContributionWorkflow(pipeline=pipeline, llm=_OfflineLLM())

    # Incomplete profile still works and emits guidance note
    result = workflow.run(
        repo_targets=["demo/py_repo"],
        level=DifficultyLevel.BEGINNER,
        limit=5,
        use_llm=False,
    )
    assert any("Developer profile has no configured" in w for w in result.warnings)
    assert [o.issue_number for o in result.opportunities] == [42]

    # Guidance for selected issue uses local repo files without inventing paths
    guidance = workflow.explain_opportunity(
        result.opportunities[0],
        local_path=py_git_repo,
        use_llm=False,
    )
    assert guidance.issue_number == 42
    assert any(rf.path == "src/auth.py" for rf in guidance.relevant_files)
    assert any(sym.name == "verify_token" for sym in guidance.relevant_symbols)
    assert "tests/test_auth.py" in guidance.existing_test_files

    # GitHub unavailability warning does not crash workflow
    def _fail_search(languages=None, limit=3):
        raise GitHubServiceError("Network offline")

    monkeypatch.setattr(
        "openbag.intelligence.contribution_workflow.search_github_repositories",
        _fail_search,
    )
    monkeypatch.chdir(isolated_openbag_env)
    offline_res = workflow.run(use_llm=False)
    assert offline_res.opportunities == []
    assert any("Network offline" in w for w in offline_res.warnings)
