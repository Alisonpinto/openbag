"""Tests for the personalised issue recommendation engine."""

from __future__ import annotations

from openbag.config import DeveloperProfile, DifficultyLevel
from openbag.intelligence import IssueAnalysis
from openbag.recommendations import RecommendationEngine


def _make_issue(
    number: int,
    title: str,
    difficulty: DifficultyLevel,
    complexity: str,
    skills: list[str],
    files: list[str],
) -> IssueAnalysis:
    return IssueAnalysis(
        issue_number=number,
        title=title,
        url=f"https://github.com/demo/repo/issues/{number}",
        difficulty=difficulty,
        estimated_complexity=complexity,
        required_skills=skills,
        relevant_files=files,
        rationale="Sample rationale.",
        suggested_starting_point="Inspect the relevant file.",
    )


def test_recommendation_scoring_explanations_and_unsuitable_filtering() -> None:
    """Strong skill/language/experience match ranks highest; unsuitable issues are excluded."""
    profile = DeveloperProfile(
        languages=["Python"],
        experience=DifficultyLevel.BEGINNER,
        knowledge=["Unit testing", "Git"],
    )
    engine = RecommendationEngine(profile=profile)

    strong_match = _make_issue(
        2,
        "Add Python unit tests for config",
        DifficultyLevel.BEGINNER,
        "Low",
        ["Python", "Unit testing"],
        ["openbag/config.py"],
    )
    stretch_match = _make_issue(
        3,
        "Update CLI table formatting",
        DifficultyLevel.INTERMEDIATE,
        "Medium",
        ["Python", "Rich"],
        ["openbag/cli/commands.py"],
    )
    unsuitable_rust = _make_issue(
        1,
        "Refactor Rust async runtime",
        DifficultyLevel.ADVANCED,
        "High",
        ["Rust", "Concurrency", "Tokio"],
        ["src/runtime.rs"],
    )

    result = engine.recommend_with_summary([unsuitable_rust, stretch_match, strong_match], limit=5)
    recs = result.recommendations

    assert [r.issue_number for r in recs] == [2, 3]
    assert result.filtered_out_count == 1
    assert recs[0].match_score > recs[1].match_score
    assert "Python" in recs[0].matched_skills
    assert recs[0].missing_skills == []
    assert "Rich" in recs[1].missing_skills

    # Every recommendation has structured explanations
    assert recs[0].explanation is not None
    assert recs[0].explanation.positive_factors
    assert "Python" in recs[0].explanation.language_match
    assert recs[1].explanation is not None
    assert recs[1].explanation.negative_factors

    # Scored directly, the Rust issue is flagged unsuitable with clear reason
    rust_scored = engine.score_issue(unsuitable_rust, profile, repo_language="Rust")
    assert rust_scored.is_suitable is False
    assert rust_scored.unsuitable_reason is not None
    assert rust_scored.match_score < recs[1].match_score


def test_language_preference_complexity_and_combined_filters() -> None:
    """Language match, complexity, and combined filters work deterministically."""
    profile = DeveloperProfile(
        languages=["Python"],
        experience=DifficultyLevel.INTERMEDIATE,
        knowledge=["APIs"],
    )
    engine = RecommendationEngine(profile=profile)

    py_issue = _make_issue(
        10,
        "Add FastAPI endpoint",
        DifficultyLevel.INTERMEDIATE,
        "Medium",
        ["Python", "APIs"],
        ["api.py"],
    )
    go_issue = _make_issue(
        11,
        "Add Go HTTP handler",
        DifficultyLevel.INTERMEDIATE,
        "Medium",
        ["Go", "APIs"],
        ["handler.go"],
    )

    py_rec = engine.score_issue(py_issue, profile, repo_language="Python")
    go_rec = engine.score_issue(go_issue, profile, repo_language="Go")
    assert py_rec.match_score > go_rec.match_score
    assert go_rec.explanation is not None
    assert "outside your preferred languages" in go_rec.explanation.language_match

    # Combined filters + empty result summary message
    empty_res = engine.recommend_with_summary(
        [py_issue, go_issue],
        level=DifficultyLevel.INTERMEDIATE,
        min_score=0.99,
        limit=1,
    )
    assert empty_res.recommendations == []
    assert "filtered out" in empty_res.summary_message


def test_incomplete_developer_profile_handled_safely() -> None:
    """Empty developer profiles do not fabricate skills and still score safely."""
    empty_profile = DeveloperProfile(
        languages=[],
        experience=DifficultyLevel.BEGINNER,
        knowledge=[],
    )
    engine = RecommendationEngine(profile=empty_profile)

    issue = _make_issue(
        5,
        "Update README",
        DifficultyLevel.BEGINNER,
        "Low",
        [],
        ["README.md"],
    )
    rec = engine.score_issue(issue)
    assert rec.matched_skills == []
    assert rec.is_suitable is True
    assert rec.explanation is not None
    assert "No preferred languages configured" in rec.explanation.language_match
