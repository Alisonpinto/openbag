"""Personalised GitHub issue recommendation engine."""

from __future__ import annotations

from pydantic import BaseModel, Field

from openbag.config import DeveloperProfile, DifficultyLevel, get_settings
from openbag.intelligence.issue_classifier import IssueAnalysis

_DIFFICULTY_ORDER: dict[DifficultyLevel, int] = {
    DifficultyLevel.BEGINNER: 0,
    DifficultyLevel.INTERMEDIATE: 1,
    DifficultyLevel.ADVANCED: 2,
}


class IssueRecommendation(BaseModel):
    """A personalised issue recommendation for a developer profile."""

    issue_number: int
    title: str
    url: str = ""
    difficulty: DifficultyLevel
    match_score: float
    matched_skills: list[str] = Field(default_factory=list)
    required_skills: list[str] = Field(default_factory=list)
    relevant_files: list[str] = Field(default_factory=list)
    why_suitable: str
    suggested_starting_point: str


class RecommendationEngine:
    """Matches classified GitHub issues against a developer's skill profile."""

    def __init__(self, profile: DeveloperProfile | None = None) -> None:
        self.profile = profile or get_settings().developer_profile

    def score_issue(
        self,
        analysis: IssueAnalysis,
        profile: DeveloperProfile | None = None,
    ) -> IssueRecommendation:
        """Score how well a classified issue fits a developer's skills and experience."""
        active_profile = profile or self.profile

        # Experience alignment (0.0 to 0.5)
        diff_gap = (
            _DIFFICULTY_ORDER[analysis.difficulty] - _DIFFICULTY_ORDER[active_profile.experience]
        )
        if diff_gap == 0:
            exp_score = 0.5
            fit_reason = f"Matches your {active_profile.experience.value} experience level"
        elif diff_gap < 0:
            exp_score = 0.35
            fit_reason = f"Accessible ({analysis.difficulty.value}) relative to your profile"
        elif diff_gap == 1:
            exp_score = 0.15
            fit_reason = f"Stretch opportunity ({analysis.difficulty.value})"
        else:
            exp_score = 0.0
            fit_reason = f"Above current {active_profile.experience.value} experience level"

        # Skill overlap (0.0 to 0.5)
        user_skills = [
            s.strip() for s in active_profile.languages + active_profile.knowledge if s.strip()
        ]
        matched_skills: list[str] = []
        searchable = " ".join(
            [
                analysis.title,
                *analysis.required_skills,
                *analysis.relevant_files,
                *analysis.labels,
            ]
        ).lower()

        for skill in user_skills:
            if skill.lower() in searchable:
                matched_skills.append(skill)

        if user_skills:
            skill_ratio = min(1.0, len(matched_skills) / max(1, min(len(user_skills), 3)))
            skill_score = 0.5 * skill_ratio
        else:
            skill_score = 0.25

        total_score = round(min(1.0, exp_score + skill_score), 2)
        if matched_skills:
            why_suitable = f"{fit_reason}; aligns with your skills in {', '.join(matched_skills)}."
        else:
            why_suitable = f"{fit_reason}."

        return IssueRecommendation(
            issue_number=analysis.issue_number,
            title=analysis.title,
            url=analysis.url,
            difficulty=analysis.difficulty,
            match_score=total_score,
            matched_skills=matched_skills,
            required_skills=analysis.required_skills,
            relevant_files=analysis.relevant_files,
            why_suitable=why_suitable,
            suggested_starting_point=analysis.suggested_starting_point,
        )

    def recommend(
        self,
        analyses: list[IssueAnalysis],
        profile: DeveloperProfile | None = None,
        level: DifficultyLevel | None = None,
        min_score: float = 0.0,
        limit: int = 5,
    ) -> list[IssueRecommendation]:
        """Rank and filter issue recommendations for a developer."""
        active_profile = profile or self.profile
        candidates = [a for a in analyses if level is None or a.difficulty == level]
        scored = [self.score_issue(item, active_profile) for item in candidates]
        filtered = [rec for rec in scored if rec.match_score >= min_score]
        filtered.sort(key=lambda r: (-r.match_score, r.issue_number))
        return filtered[:limit]
