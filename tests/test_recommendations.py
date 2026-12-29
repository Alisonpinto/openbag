"""Tests for the personalised issue recommendation engine."""

from __future__ import annotations

from openbag.config import DeveloperProfile, DifficultyLevel
from openbag.intelligence import IssueAnalysis
from openbag.recommendations import RecommendationEngine


def test_recommendation_scoring_and_filtering() -> None:
    """RecommendationEngine ranks matching skills and experience higher and applies filters."""
    profile = DeveloperProfile(
        languages=["Python"],
        experience=DifficultyLevel.BEGINNER,
        knowledge=["Unit testing", "Git"],
    )
    engine = RecommendationEngine(profile=profile)

    issues = [
        IssueAnalysis(
            issue_number=1,
            title="Refactor Rust async runtime",
            url="https://github.com/demo/repo/issues/1",
            difficulty=DifficultyLevel.ADVANCED,
            estimated_complexity="High",
            required_skills=["Rust", "Concurrency"],
            relevant_files=["src/runtime.rs"],
            rationale="Deep concurrency change.",
            suggested_starting_point="Study tokio tasks.",
        ),
        IssueAnalysis(
            issue_number=2,
            title="Add Python unit tests for config",
            url="https://github.com/demo/repo/issues/2",
            difficulty=DifficultyLevel.BEGINNER,
            estimated_complexity="Low",
            required_skills=["Python", "Unit testing"],
            relevant_files=["openbag/config.py"],
            rationale="Isolated test addition.",
            suggested_starting_point="Add tests in tests/test_config.py.",
        ),
        IssueAnalysis(
            issue_number=3,
            title="Update CLI table formatting",
            url="https://github.com/demo/repo/issues/3",
            difficulty=DifficultyLevel.INTERMEDIATE,
            estimated_complexity="Medium",
            required_skills=["Python"],
            relevant_files=["openbag/cli/commands.py"],
            rationale="Moderate CLI change.",
            suggested_starting_point="Inspect commands.py.",
        ),
    ]

    recs = engine.recommend(issues, limit=5)
    assert [r.issue_number for r in recs] == [2, 3, 1]
    assert recs[0].match_score > recs[1].match_score > recs[2].match_score
    assert "Python" in recs[0].matched_skills
    assert "Unit testing" in recs[0].matched_skills

    beginner_only = engine.recommend(issues, level=DifficultyLevel.BEGINNER, min_score=0.7)
    assert [r.issue_number for r in beginner_only] == [2]
