"""Personalised GitHub issue recommendation engine."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from openbag.config import DeveloperProfile, DifficultyLevel, get_settings
from openbag.intelligence.issue_classifier import IssueAnalysis

_DIFFICULTY_ORDER: dict[DifficultyLevel, int] = {
    DifficultyLevel.BEGINNER: 0,
    DifficultyLevel.INTERMEDIATE: 1,
    DifficultyLevel.ADVANCED: 2,
}

_EXT_TO_LANGUAGE: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".rs": "rust",
    ".go": "go",
    ".java": "java",
    ".rb": "ruby",
}

_KNOWN_LANGUAGES = frozenset(
    {"python", "javascript", "typescript", "rust", "go", "java", "ruby", "c++", "bash"}
)


class RecommendationExplanation(BaseModel):
    """Human-readable breakdown of why an issue was scored and recommended."""

    skill_match: str
    experience_compatibility: str
    language_match: str
    complexity_note: str
    positive_factors: list[str] = Field(default_factory=list)
    negative_factors: list[str] = Field(default_factory=list)


class IssueRecommendation(BaseModel):
    """A personalised issue recommendation for a developer profile."""

    issue_number: int
    title: str
    url: str = ""
    difficulty: DifficultyLevel
    match_score: float
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    required_skills: list[str] = Field(default_factory=list)
    relevant_files: list[str] = Field(default_factory=list)
    estimated_complexity: str = "Medium"
    why_suitable: str
    suggested_starting_point: str
    explanation: RecommendationExplanation | None = None
    is_suitable: bool = True
    unsuitable_reason: str | None = None


class RecommendationResult(BaseModel):
    """Ranked recommendations along with filtering diagnostics."""

    recommendations: list[IssueRecommendation] = Field(default_factory=list)
    filtered_out_count: int = 0
    summary_message: str = ""


def _infer_issue_languages(
    analysis: IssueAnalysis,
    repo_language: str | None = None,
) -> set[str]:
    """Infer programming languages associated with an issue from metadata."""
    langs: set[str] = set()
    if repo_language and repo_language.strip():
        langs.add(repo_language.strip().lower())
    for rf in analysis.relevant_files:
        ext = Path(rf).suffix.lower()
        if ext in _EXT_TO_LANGUAGE:
            langs.add(_EXT_TO_LANGUAGE[ext])
    for token in analysis.required_skills + analysis.labels:
        low = token.strip().lower()
        for known in _KNOWN_LANGUAGES:
            if known in low:
                langs.add(known)
    return langs


class RecommendationEngine:
    """Matches classified GitHub issues against a developer's skill profile."""

    def __init__(self, profile: DeveloperProfile | None = None) -> None:
        self.profile = profile or get_settings().developer_profile

    def score_issue(
        self,
        analysis: IssueAnalysis,
        profile: DeveloperProfile | None = None,
        repo_language: str | None = None,
    ) -> IssueRecommendation:
        """Score how well a classified issue fits a developer's skills and experience."""
        active_profile = profile or self.profile
        positive: list[str] = []
        negative: list[str] = []

        user_skills = [
            s.strip() for s in active_profile.languages + active_profile.knowledge if s.strip()
        ]
        user_skills_lower = [s.lower() for s in user_skills]

        # 1. Skill match (0.00 to 0.35)
        matched_skills: list[str] = []
        missing_skills: list[str] = []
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

        for req in analysis.required_skills:
            req_low = req.lower()
            if any(us in req_low or req_low in us for us in user_skills_lower):
                continue
            missing_skills.append(req)

        if analysis.required_skills:
            matched_req_count = len(analysis.required_skills) - len(missing_skills)
            skill_ratio = matched_req_count / len(analysis.required_skills)
            skill_score = 0.35 * skill_ratio
            if matched_req_count > 0:
                positive.append(
                    f"Matches {matched_req_count} of {len(analysis.required_skills)} "
                    "required skills."
                )
            if missing_skills:
                if len(missing_skills) == 1 and matched_req_count > 0:
                    positive.append(f"Manageable learning opportunity ({missing_skills[0]}).")
                else:
                    negative.append(f"Missing skills: {', '.join(missing_skills)}.")
            skill_explain = (
                f"Matched: {', '.join(matched_skills) or 'None'}; "
                f"Unfamiliar: {', '.join(missing_skills) or 'None'}."
            )
        else:
            skill_score = 0.15
            skill_explain = "No explicit required skills were listed for this issue."
            negative.append("Limited required-skill metadata.")

        # 2. Experience compatibility (0.00 to 0.30)
        diff_gap = (
            _DIFFICULTY_ORDER[analysis.difficulty] - _DIFFICULTY_ORDER[active_profile.experience]
        )
        if diff_gap == 0:
            exp_score = 0.30
            exp_explain = f"Matches your {active_profile.experience.value} experience level."
            positive.append(exp_explain)
        elif diff_gap < 0:
            exp_score = 0.22
            exp_explain = (
                f"Accessible ({analysis.difficulty.value}) for your "
                f"{active_profile.experience.value} level."
            )
            positive.append(exp_explain)
        elif diff_gap == 1:
            exp_score = 0.10
            exp_explain = (
                f"Stretch opportunity ({analysis.difficulty.value}) one level above "
                f"{active_profile.experience.value}."
            )
            negative.append(exp_explain)
        else:
            exp_score = 0.0
            exp_explain = (
                f"Estimated difficulty ({analysis.difficulty.value}) is well above your "
                f"{active_profile.experience.value} experience level."
            )
            negative.append(exp_explain)

        # 3. Programming language preferences (0.00 to 0.20)
        issue_langs = _infer_issue_languages(analysis, repo_language=repo_language)
        pref_langs = [lang.strip() for lang in active_profile.languages if lang.strip()]
        if pref_langs and issue_langs:
            matched_langs = [lang for lang in pref_langs if lang.lower() in issue_langs]
            if matched_langs:
                lang_score = 0.20
                for ml in matched_langs:
                    if ml not in matched_skills:
                        matched_skills.append(ml)
                lang_explain = f"Matches preferred language: {', '.join(matched_langs)}."
                positive.append(lang_explain)
            else:
                lang_score = 0.0
                lang_explain = (
                    f"Uses {', '.join(sorted(issue_langs))}, which is outside your "
                    f"preferred languages ({', '.join(pref_langs)})."
                )
                negative.append(lang_explain)
        elif not pref_langs:
            lang_score = 0.10
            lang_explain = "No preferred languages configured in your profile."
        else:
            lang_score = 0.10
            lang_explain = "Programming language could not be determined from issue metadata."

        # 4. Complexity compatibility (0.00 to 0.15)
        comp = analysis.estimated_complexity.strip().capitalize() or "Medium"
        if comp == "Low":
            comp_score = 0.15 if active_profile.experience != DifficultyLevel.ADVANCED else 0.10
            comp_explain = "Low estimated complexity (estimate only)."
            positive.append("Low estimated complexity.")
        elif comp == "High":
            if active_profile.experience == DifficultyLevel.ADVANCED:
                comp_score = 0.15
                comp_explain = "High estimated complexity aligns with advanced experience."
            elif active_profile.experience == DifficultyLevel.INTERMEDIATE:
                comp_score = 0.06
                comp_explain = "High estimated complexity may require extra investigation."
                negative.append(comp_explain)
            else:
                comp_score = 0.0
                comp_explain = "High estimated complexity is unsuitable for beginners."
                negative.append(comp_explain)
        else:
            comp_score = 0.12 if active_profile.experience != DifficultyLevel.BEGINNER else 0.08
            comp_explain = "Medium estimated complexity (estimate only)."

        raw_score = skill_score + exp_score + lang_score + comp_score
        total_score = round(min(1.0, max(0.0, raw_score)), 2)

        # Suitability check
        unsuitable_reason: str | None = None
        if diff_gap >= 2:
            unsuitable_reason = exp_explain
        elif len(missing_skills) >= 3 and not matched_skills:
            unsuitable_reason = (
                f"Requires {len(missing_skills)} unfamiliar skills with no profile overlap."
            )
        elif total_score < 0.25:
            unsuitable_reason = "Overall compatibility score is too low for a good match."

        is_suitable = unsuitable_reason is None
        explanation = RecommendationExplanation(
            skill_match=skill_explain,
            experience_compatibility=exp_explain,
            language_match=lang_explain,
            complexity_note=comp_explain,
            positive_factors=positive,
            negative_factors=negative,
        )

        summary_parts = [exp_explain]
        if matched_skills:
            summary_parts.append(f"Aligns with {', '.join(matched_skills)}.")
        if missing_skills:
            summary_parts.append(f"Missing: {', '.join(missing_skills[:3])}.")
        why_suitable = " ".join(summary_parts)

        return IssueRecommendation(
            issue_number=analysis.issue_number,
            title=analysis.title,
            url=analysis.url,
            difficulty=analysis.difficulty,
            match_score=total_score,
            matched_skills=matched_skills,
            missing_skills=missing_skills,
            required_skills=analysis.required_skills,
            relevant_files=analysis.relevant_files,
            estimated_complexity=comp,
            why_suitable=why_suitable,
            suggested_starting_point=analysis.suggested_starting_point,
            explanation=explanation,
            is_suitable=is_suitable,
            unsuitable_reason=unsuitable_reason,
        )

    def recommend_with_summary(
        self,
        analyses: list[IssueAnalysis],
        profile: DeveloperProfile | None = None,
        level: DifficultyLevel | None = None,
        min_score: float = 0.0,
        limit: int = 5,
        repo_language: str | None = None,
    ) -> RecommendationResult:
        """Rank, filter unsuitable issues, and explain why if none remain."""
        active_profile = profile or self.profile
        candidates = [a for a in analyses if level is None or a.difficulty == level]
        scored = [
            self.score_issue(item, active_profile, repo_language=repo_language)
            for item in candidates
        ]

        filtered: list[IssueRecommendation] = []
        excluded = 0
        for rec in scored:
            if level is None and not rec.is_suitable:
                excluded += 1
                continue
            if rec.match_score < min_score:
                excluded += 1
                continue
            filtered.append(rec)

        filtered.sort(key=lambda r: (-r.match_score, r.issue_number))
        top = filtered[:limit]

        message = ""
        if not top and candidates:
            message = (
                f"{excluded} issue(s) were filtered out because they were unsuitable for your "
                "experience/skills or fell below --min-score."
            )
        elif not candidates:
            message = "No issues matched the requested difficulty filter."

        return RecommendationResult(
            recommendations=top,
            filtered_out_count=excluded,
            summary_message=message,
        )

    def recommend(
        self,
        analyses: list[IssueAnalysis],
        profile: DeveloperProfile | None = None,
        level: DifficultyLevel | None = None,
        min_score: float = 0.0,
        limit: int = 5,
        repo_language: str | None = None,
    ) -> list[IssueRecommendation]:
        """Rank and filter issue recommendations for a developer."""
        return self.recommend_with_summary(
            analyses=analyses,
            profile=profile,
            level=level,
            min_score=min_score,
            limit=limit,
            repo_language=repo_language,
        ).recommendations
