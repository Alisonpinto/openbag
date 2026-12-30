"""End-to-end contribution discovery workflow orchestrator."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from openbag.config import DeveloperProfile, DifficultyLevel, get_settings
from openbag.github.client import GitHubServiceError, parse_github_repo_url
from openbag.github.issues import GitHubIssue, fetch_issue_detail, fetch_open_issues
from openbag.github.repositories import (
    load_local_git_repository,
    search_github_repositories,
)
from openbag.intelligence.issue_classifier import IssueClassifier
from openbag.intelligence.issue_guidance import IssueGuidance, IssueGuidanceGenerator
from openbag.llm import LLMProvider, OllamaClient
from openbag.rag import RAGPipeline
from openbag.recommendations import RecommendationEngine, RecommendationExplanation
from openbag.repository import LoadedFile, load_local_repository_files


class DeveloperProfileSummary(BaseModel):
    """Summary of the active developer skill profile and personalisation status."""

    languages: list[str] = Field(default_factory=list)
    experience: DifficultyLevel = DifficultyLevel.BEGINNER
    knowledge: list[str] = Field(default_factory=list)
    is_complete: bool = False
    guidance_note: str = ""


class RepositoryCandidate(BaseModel):
    """A candidate repository discovered for contribution analysis."""

    slug: str
    source: str  # "explicit", "local", "github_search"
    language: str | None = None
    stars: int = 0
    is_indexed: bool = False
    local_path: Path | None = None


class ContributionOpportunity(BaseModel):
    """A ranked, non-duplicate GitHub issue opportunity."""

    repo_slug: str
    issue_number: int
    title: str
    url: str = ""
    difficulty: DifficultyLevel
    match_score: float
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    required_skills: list[str] = Field(default_factory=list)
    relevant_files: list[str] = Field(default_factory=list)
    why_suitable: str
    suggested_starting_point: str
    explanation: RecommendationExplanation | None = None
    labels: list[str] = Field(default_factory=list)


class WorkflowStep(BaseModel):
    """Execution status of a workflow stage."""

    name: str
    status: str  # "completed", "skipped", "warning"
    detail: str


class ContributionWorkflowResult(BaseModel):
    """Complete output of a `ContributionWorkflow.run()` execution."""

    profile_summary: DeveloperProfileSummary
    repositories: list[RepositoryCandidate] = Field(default_factory=list)
    opportunities: list[ContributionOpportunity] = Field(default_factory=list)
    steps: list[WorkflowStep] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ContributionWorkflow:
    """Orchestrates profile loading, repo/issue discovery, ranking, and issue guidance."""

    def __init__(
        self,
        pipeline: RAGPipeline | None = None,
        llm: LLMProvider | None = None,
    ) -> None:
        self.pipeline = pipeline or RAGPipeline()
        self.llm = llm or OllamaClient()
        self._issue_cache: dict[str, list[GitHubIssue]] = {}
        self._guidance_cache: dict[tuple[str, int], IssueGuidance] = {}

    @staticmethod
    def load_profile(
        languages: list[str] | None = None,
        experience: DifficultyLevel | None = None,
    ) -> tuple[DeveloperProfile, DeveloperProfileSummary]:
        """Load `DeveloperProfile` from settings with optional CLI overrides."""
        base = get_settings().developer_profile
        resolved = DeveloperProfile(
            languages=languages if languages is not None else base.languages,
            experience=experience or base.experience,
            knowledge=base.knowledge,
        )
        is_complete = bool(resolved.languages or resolved.knowledge)
        note = (
            ""
            if is_complete
            else (
                "Developer profile has no configured languages or skills. "
                "Set OPENBAG_DEV_LANGUAGES / OPENBAG_DEV_KNOWLEDGE in .env or pass --language "
                "for more personalised recommendations."
            )
        )
        summary = DeveloperProfileSummary(
            languages=resolved.languages,
            experience=resolved.experience,
            knowledge=resolved.knowledge,
            is_complete=is_complete,
            guidance_note=note,
        )
        return resolved, summary

    def discover_repositories(
        self,
        repo_targets: list[str] | None,
        profile: DeveloperProfile,
        max_repos: int = 3,
    ) -> tuple[list[RepositoryCandidate], list[str]]:
        """Resolve explicit, local, or public GitHub candidate repositories."""
        candidates: list[RepositoryCandidate] = []
        seen_slugs: set[str] = set()
        warnings: list[str] = []

        def _add_candidate(cand: RepositoryCandidate) -> None:
            key = cand.slug.lower()
            if key not in seen_slugs:
                seen_slugs.add(key)
                candidates.append(cand)

        if repo_targets:
            for target in repo_targets:
                local_path = Path(target)
                if local_path.exists():
                    try:
                        meta = load_local_git_repository(local_path)
                        if meta.github_slug:
                            _add_candidate(
                                RepositoryCandidate(
                                    slug=meta.github_slug,
                                    source="local",
                                    language=meta.language,
                                    is_indexed=self.pipeline.retriever.index_size(meta.github_slug)
                                    > 0,
                                    local_path=local_path.resolve(),
                                )
                            )
                        else:
                            warnings.append(
                                f"Local repository '{target}' has no GitHub remote "
                                "for issue lookup."
                            )
                    except GitHubServiceError as exc:
                        warnings.append(str(exc))
                else:
                    try:
                        slug = parse_github_repo_url(target)
                        _add_candidate(
                            RepositoryCandidate(
                                slug=slug,
                                source="explicit",
                                is_indexed=self.pipeline.retriever.index_size(slug) > 0,
                            )
                        )
                    except GitHubServiceError as exc:
                        warnings.append(str(exc))
            return candidates, warnings

        # Check current working directory if it is a Git repository with a GitHub remote
        try:
            local_meta = load_local_git_repository(Path.cwd())
            if local_meta.github_slug:
                _add_candidate(
                    RepositoryCandidate(
                        slug=local_meta.github_slug,
                        source="local",
                        language=local_meta.language,
                        is_indexed=self.pipeline.retriever.index_size(local_meta.github_slug) > 0,
                        local_path=Path.cwd().resolve(),
                    )
                )
        except GitHubServiceError:
            pass

        # Discover public repositories matching developer languages
        if len(candidates) < max_repos:
            try:
                found = search_github_repositories(
                    languages=profile.languages or None,
                    limit=max_repos,
                )
                for meta in found:
                    _add_candidate(
                        RepositoryCandidate(
                            slug=meta.full_name,
                            source="github_search",
                            language=meta.language,
                            stars=meta.stars,
                            is_indexed=self.pipeline.retriever.index_size(meta.full_name) > 0,
                        )
                    )
            except GitHubServiceError as exc:
                warnings.append(f"GitHub repository discovery skipped: {exc}")

        return candidates[:max_repos], warnings

    def discover_and_rank_opportunities(
        self,
        candidates: list[RepositoryCandidate],
        profile: DeveloperProfile,
        level: DifficultyLevel | None = None,
        limit: int = 5,
        use_llm: bool = True,
    ) -> tuple[list[ContributionOpportunity], list[str]]:
        """Fetch, filter, classify, and rank open issues across candidate repositories."""
        warnings: list[str] = []
        classifier = IssueClassifier(pipeline=self.pipeline, llm=self.llm)
        engine = RecommendationEngine(profile=profile)

        all_opportunities: list[ContributionOpportunity] = []
        seen_issues: set[tuple[str, int]] = set()
        seen_titles: set[tuple[str, str]] = set()

        for cand in candidates:
            try:
                if cand.slug not in self._issue_cache:
                    self._issue_cache[cand.slug] = fetch_open_issues(
                        cand.slug,
                        limit=max(limit * 2, 10),
                    )
                issues = self._issue_cache[cand.slug]
            except GitHubServiceError as exc:
                warnings.append(f"{cand.slug}: {exc}")
                continue

            filtered_issues: list[GitHubIssue] = []
            for issue in issues:
                if issue.is_pull_request or issue.state.lower() != "open":
                    continue
                if not issue.body.strip() and not issue.labels:
                    continue
                key = (cand.slug.lower(), issue.number)
                title_key = (cand.slug.lower(), issue.title.strip().lower())
                if key in seen_issues or title_key in seen_titles:
                    continue
                seen_issues.add(key)
                seen_titles.add(title_key)
                filtered_issues.append(issue)

            if not filtered_issues:
                continue

            if use_llm:
                analyses = classifier.classify_issues(cand.slug, filtered_issues)
            else:
                analyses = [classifier._heuristic_classify(issue, []) for issue in filtered_issues]

            rec_result = engine.recommend_with_summary(
                analyses,
                profile=profile,
                level=level,
                limit=max(limit * 2, 10),
                repo_language=cand.language,
            )
            if not rec_result.recommendations and rec_result.summary_message:
                warnings.append(f"{cand.slug}: {rec_result.summary_message}")

            for rec in rec_result.recommendations:
                analysis_match = next(
                    (a for a in analyses if a.issue_number == rec.issue_number),
                    None,
                )
                all_opportunities.append(
                    ContributionOpportunity(
                        repo_slug=cand.slug,
                        issue_number=rec.issue_number,
                        title=rec.title,
                        url=rec.url,
                        difficulty=rec.difficulty,
                        match_score=rec.match_score,
                        matched_skills=rec.matched_skills,
                        missing_skills=rec.missing_skills,
                        required_skills=rec.required_skills,
                        relevant_files=rec.relevant_files,
                        why_suitable=rec.why_suitable,
                        suggested_starting_point=rec.suggested_starting_point,
                        explanation=rec.explanation,
                        labels=analysis_match.labels if analysis_match else [],
                    )
                )

        all_opportunities.sort(key=lambda o: (-o.match_score, o.issue_number))
        return all_opportunities[:limit], warnings

    def explain_opportunity(
        self,
        opportunity: ContributionOpportunity,
        local_path: Path | None = None,
        use_llm: bool = True,
    ) -> IssueGuidance:
        """Generate or return cached detailed `IssueGuidance` for a selected opportunity."""
        cache_key = (opportunity.repo_slug.lower(), opportunity.issue_number)
        if cache_key in self._guidance_cache:
            return self._guidance_cache[cache_key]

        issue = fetch_issue_detail(opportunity.repo_slug, opportunity.issue_number)
        loaded_files: list[LoadedFile] | None = None
        if local_path is not None and local_path.exists():
            try:
                loaded_files = load_local_repository_files(local_path)
            except GitHubServiceError:
                loaded_files = None

        generator = IssueGuidanceGenerator(pipeline=self.pipeline, llm=self.llm)
        guidance = generator.generate(
            repo_name=opportunity.repo_slug,
            issue=issue,
            loaded_files=loaded_files,
            use_llm=use_llm,
        )
        self._guidance_cache[cache_key] = guidance
        return guidance

    def run(
        self,
        repo_targets: list[str] | None = None,
        languages: list[str] | None = None,
        experience: DifficultyLevel | None = None,
        level: DifficultyLevel | None = None,
        limit: int = 5,
        use_llm: bool = True,
    ) -> ContributionWorkflowResult:
        """Execute the full contribution discovery workflow."""
        steps: list[WorkflowStep] = []
        warnings: list[str] = []

        profile, profile_summary = self.load_profile(languages=languages, experience=experience)
        steps.append(
            WorkflowStep(
                name="Load Developer Profile",
                status="completed" if profile_summary.is_complete else "warning",
                detail=(
                    f"experience={profile.experience.value}, "
                    f"languages={profile.languages or ['any']}"
                ),
            )
        )
        if profile_summary.guidance_note:
            warnings.append(profile_summary.guidance_note)

        candidates, repo_warnings = self.discover_repositories(repo_targets, profile)
        warnings.extend(repo_warnings)
        steps.append(
            WorkflowStep(
                name="Discover Repositories",
                status="completed" if candidates else "warning",
                detail=f"Found {len(candidates)} candidate repository(ies).",
            )
        )

        if not candidates:
            return ContributionWorkflowResult(
                profile_summary=profile_summary,
                repositories=[],
                opportunities=[],
                steps=steps,
                warnings=warnings,
            )

        opportunities, issue_warnings = self.discover_and_rank_opportunities(
            candidates=candidates,
            profile=profile,
            level=level,
            limit=limit,
            use_llm=use_llm,
        )
        warnings.extend(issue_warnings)
        steps.append(
            WorkflowStep(
                name="Rank Contribution Opportunities",
                status="completed" if opportunities else "warning",
                detail=f"Ranked {len(opportunities)} matching issue(s).",
            )
        )

        return ContributionWorkflowResult(
            profile_summary=profile_summary,
            repositories=candidates,
            opportunities=opportunities,
            steps=steps,
            warnings=warnings,
        )
