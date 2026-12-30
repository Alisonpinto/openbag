"""Tests for Issue #9 end-to-end start-contributing workflow."""

from __future__ import annotations

from pathlib import Path

from git import Repo
from typer.testing import CliRunner

from openbag.config import DifficultyLevel
from openbag.github import GitHubIssue, GitHubServiceError, RepositoryMetadata
from openbag.intelligence import ContributionWorkflow
from openbag.main import app


def test_profile_loading_and_missing_fields_warning(monkeypatch, tmp_path: Path) -> None:
    """Incomplete developer profiles trigger guidance notes without inventing skills."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENBAG_DEV_LANGUAGES", raising=False)
    monkeypatch.delenv("OPENBAG_DEV_KNOWLEDGE", raising=False)

    profile, summary = ContributionWorkflow.load_profile()
    assert summary.is_complete is False
    assert "OPENBAG_DEV_LANGUAGES" in summary.guidance_note
    assert profile.languages == []

    override_profile, override_summary = ContributionWorkflow.load_profile(
        languages=["Python"],
        experience=DifficultyLevel.INTERMEDIATE,
    )
    assert override_summary.is_complete is True
    assert override_profile.languages == ["Python"]
    assert override_profile.experience == DifficultyLevel.INTERMEDIATE


def test_workflow_discovery_filtering_dedup_caching_and_errors(monkeypatch, tmp_path: Path) -> None:
    """Workflow excludes PRs/duplicates, handles failing repos, and caches issues/guidance."""
    fetch_calls = 0

    def mock_fetch_open_issues(slug: str, limit: int = 20):
        nonlocal fetch_calls
        fetch_calls += 1
        if slug == "bad/repo":
            raise GitHubServiceError("GitHub API rate limit exceeded.")
        return [
            GitHubIssue(
                number=10,
                title="PR ignored",
                body="Pull request",
                is_pull_request=True,
            ),
            GitHubIssue(
                number=11,
                title="Add Python unit tests",
                body="Add pytest coverage for auth.py.",
                labels=["good first issue"],
                url="https://github.com/good/repo/issues/11",
            ),
            GitHubIssue(
                number=12,
                title="Add Python unit tests",
                body="Duplicate title should be excluded.",
                labels=["good first issue"],
            ),
            GitHubIssue(
                number=13,
                title="Refactor async core",
                body="Major concurrency architecture refactor across modules.",
                labels=["architecture"],
            ),
        ]

    monkeypatch.setattr(
        "openbag.intelligence.contribution_workflow.fetch_open_issues",
        mock_fetch_open_issues,
    )

    workflow = ContributionWorkflow()
    result = workflow.run(
        repo_targets=["bad/repo", "good/repo"],
        languages=["Python"],
        experience=DifficultyLevel.BEGINNER,
        level=DifficultyLevel.BEGINNER,
        limit=5,
        use_llm=False,
    )

    assert any("rate limit" in w for w in result.warnings)
    assert [o.issue_number for o in result.opportunities] == [11]
    assert result.opportunities[0].matched_skills == ["Python"]
    assert fetch_calls == 2

    # Second ranking call reuses cached issues for good/repo
    cached_opps, _ = workflow.discover_and_rank_opportunities(
        [c for c in result.repositories if c.slug == "good/repo"],
        profile=ContributionWorkflow.load_profile(languages=["Python"])[0],
        level=DifficultyLevel.BEGINNER,
        use_llm=False,
    )
    assert fetch_calls == 2
    assert len(cached_opps) == 1

    # Selected issue explanation with local repo files & caching
    local_repo = tmp_path / "local"
    local_repo.mkdir()
    r = Repo.init(local_repo)
    (local_repo / "auth.py").write_text("def verify():\n    return True\n", encoding="utf-8")
    r.index.add(["auth.py"])

    detail_calls = 0

    def mock_fetch_detail(slug: str, num: int) -> GitHubIssue:
        nonlocal detail_calls
        detail_calls += 1
        return GitHubIssue(
            number=num,
            title="Add Python unit tests",
            body="Add pytest coverage for auth.py.",
            labels=["good first issue"],
        )

    monkeypatch.setattr(
        "openbag.intelligence.contribution_workflow.fetch_issue_detail",
        mock_fetch_detail,
    )

    g1 = workflow.explain_opportunity(result.opportunities[0], local_path=local_repo, use_llm=False)
    g2 = workflow.explain_opportunity(result.opportunities[0], local_path=local_repo, use_llm=False)
    assert detail_calls == 1
    assert g1 is g2
    assert any(rf.path == "auth.py" for rf in g1.relevant_files)


def test_cli_start_contributing_interactive_and_non_interactive(monkeypatch) -> None:
    """`openbag start-contributing` works both interactively and non-interactively."""
    monkeypatch.setattr(
        "openbag.intelligence.contribution_workflow.search_github_repositories",
        lambda languages=None, limit=3: [
            RepositoryMetadata(
                full_name="octocat/Hello-World",
                language="Python",
                stars=100,
                github_slug="octocat/Hello-World",
            )
        ],
    )
    monkeypatch.setattr(
        "openbag.intelligence.contribution_workflow.fetch_open_issues",
        lambda slug, limit=10: [
            GitHubIssue(
                number=42,
                title="Improve CLI help",
                body="Clarify Python CLI flags in README.",
                labels=["good first issue"],
                url="https://github.com/octocat/Hello-World/issues/42",
            )
        ],
    )
    monkeypatch.setattr(
        "openbag.intelligence.contribution_workflow.fetch_issue_detail",
        lambda slug, num: GitHubIssue(
            number=42,
            title="Improve CLI help",
            body="Clarify Python CLI flags in README.",
            labels=["good first issue"],
            url="https://github.com/octocat/Hello-World/issues/42",
        ),
    )

    runner = CliRunner()

    # Non-interactive run
    non_int = runner.invoke(
        app,
        [
            "start-contributing",
            "--repo",
            "octocat/Hello-World",
            "--language",
            "Python",
            "--level",
            "beginner",
            "--limit",
            "5",
            "--no-ai",
            "--non-interactive",
        ],
    )
    assert non_int.exit_code == 0
    assert "OpenBag Contribution Discovery" in non_int.stdout
    assert "#42" in non_int.stdout
    assert "Improve" in non_int.stdout

    # Interactive selection + invalid choice + sub-actions + quit
    interactive_res = runner.invoke(
        app,
        [
            "start-contributing",
            "--repo",
            "octocat/Hello-World",
            "--language",
            "Python",
            "--no-ai",
        ],
        input="99\n1\np\nt\nb\nq\n",
    )
    assert interactive_res.exit_code == 0
    assert "Invalid selection" in interactive_res.stdout
    assert "Suggested Implementation Plan" in interactive_res.stdout


def test_cli_start_contributing_empty_results(monkeypatch, tmp_path: Path) -> None:
    """Gracefully handles no matching repositories or open issues."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "openbag.intelligence.contribution_workflow.search_github_repositories",
        lambda languages=None, limit=3: [],
    )
    runner = CliRunner()
    res = runner.invoke(app, ["start-contributing", "--no-ai", "--non-interactive"])
    assert res.exit_code == 0
    assert "No Opportunities Found" in res.stdout
