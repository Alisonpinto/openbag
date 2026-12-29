"""GitHub issue analysis and difficulty classification."""

from __future__ import annotations

import json
import re

from pydantic import BaseModel, Field

from openbag.config import DifficultyLevel
from openbag.github.issues import GitHubIssue
from openbag.llm import LLMError, LLMProvider, OllamaClient
from openbag.rag import RAGPipeline

_BEGINNER_LABELS = frozenset(
    {"good first issue", "beginner", "easy", "starter", "documentation", "docs"}
)
_ADVANCED_LABELS = frozenset(
    {"architecture", "breaking", "security", "performance", "concurrency", "refactor", "hard"}
)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


class IssueAnalysis(BaseModel):
    """Structured difficulty classification and implementation guidance for a GitHub issue."""

    issue_number: int
    title: str
    url: str = ""
    difficulty: DifficultyLevel
    estimated_complexity: str
    required_skills: list[str] = Field(default_factory=list)
    relevant_files: list[str] = Field(default_factory=list)
    rationale: str
    suggested_starting_point: str
    labels: list[str] = Field(default_factory=list)


class IssueClassifier:
    """Analyses GitHub issues using metadata, discussion comments, and RAG code context."""

    def __init__(
        self,
        pipeline: RAGPipeline | None = None,
        llm: LLMProvider | None = None,
    ) -> None:
        self.pipeline = pipeline or RAGPipeline()
        self.llm = llm or OllamaClient()

    def classify_issue(
        self,
        repo_name: str,
        issue: GitHubIssue,
        top_k: int = 5,
    ) -> IssueAnalysis:
        """Analyse a single GitHub issue and estimate its difficulty."""
        search_query = f"{issue.title}\n{issue.body[:500]}"
        matches = self.pipeline.retrieve_context(repo_name, search_query, top_k=top_k)

        relevant_files: list[str] = []
        seen_files: set[str] = set()
        for match in matches:
            if match.file_path not in seen_files:
                seen_files.add(match.file_path)
                relevant_files.append(match.file_path)

        context = self.pipeline.format_context(matches)
        prompt = self._build_prompt(repo_name, issue, context)
        system_prompt = (
            "You are OpenBag, an expert open-source maintainer. Classify the GitHub issue "
            "difficulty (beginner, intermediate, or advanced) based on technical complexity, "
            "affected files, and discussion—not just labels. Respond ONLY with valid JSON "
            'matching: {"difficulty": "beginner|intermediate|advanced", '
            '"estimated_complexity": "Low|Medium|High", '
            '"required_skills": ["..."], "relevant_files": ["..."], '
            '"rationale": "...", "suggested_starting_point": "..."}.'
        )

        try:
            raw_response = self.llm.generate(prompt, system_prompt=system_prompt)
            return self._parse_llm_response(raw_response, issue, relevant_files)
        except (LLMError, ValueError, KeyError):
            return self._heuristic_classify(issue, relevant_files)

    def classify_issues(
        self,
        repo_name: str,
        issues: list[GitHubIssue],
        level: DifficultyLevel | None = None,
        top_k: int = 5,
    ) -> list[IssueAnalysis]:
        """Classify a list of issues and optionally filter by difficulty level."""
        analyses = [self.classify_issue(repo_name, issue, top_k=top_k) for issue in issues]
        if level is not None:
            return [item for item in analyses if item.difficulty == level]
        return analyses

    @staticmethod
    def _build_prompt(repo_name: str, issue: GitHubIssue, context: str) -> str:
        labels_str = ", ".join(issue.labels) if issue.labels else "None"
        comments_text = (
            "\n".join(f"- @{c.author}: {c.body[:250]}" for c in issue.comments[:5]) or "None"
        )
        code_section = context or "No indexed repository context available."

        return (
            f"Repository: {repo_name}\n"
            f"Issue #{issue.number}: {issue.title}\n"
            f"Labels: {labels_str}\n"
            f"Description:\n{issue.body[:1200] or 'No description provided.'}\n\n"
            f"Recent Comments ({issue.comments_count} total):\n{comments_text}\n\n"
            f"Retrieved Code Context:\n{code_section}\n"
        )

    @staticmethod
    def _parse_llm_response(
        raw_response: str,
        issue: GitHubIssue,
        fallback_files: list[str],
    ) -> IssueAnalysis:
        match = _JSON_FENCE_RE.search(raw_response)
        json_text = match.group(1) if match else raw_response.strip()
        data = json.loads(json_text)
        if not isinstance(data, dict):
            raise ValueError("LLM classification output is not a JSON object.")

        raw_diff = str(data.get("difficulty", "intermediate")).strip().lower()
        difficulty = DifficultyLevel(raw_diff)
        complexity_map = {
            DifficultyLevel.BEGINNER: "Low",
            DifficultyLevel.INTERMEDIATE: "Medium",
            DifficultyLevel.ADVANCED: "High",
        }
        estimated_complexity = str(data.get("estimated_complexity") or complexity_map[difficulty])
        skills = [str(s) for s in data.get("required_skills", []) if str(s).strip()]
        files = [str(f) for f in data.get("relevant_files", []) if str(f).strip()]
        rationale = str(data.get("rationale") or "").strip()
        starting_point = str(data.get("suggested_starting_point") or "").strip()

        if not rationale or not starting_point:
            raise ValueError("Incomplete classification fields in LLM response.")

        return IssueAnalysis(
            issue_number=issue.number,
            title=issue.title,
            url=issue.url,
            difficulty=difficulty,
            estimated_complexity=estimated_complexity,
            required_skills=skills or ["Git", "Debugging"],
            relevant_files=files or fallback_files,
            rationale=rationale,
            suggested_starting_point=starting_point,
            labels=issue.labels,
        )

    @staticmethod
    def _heuristic_classify(
        issue: GitHubIssue,
        relevant_files: list[str],
    ) -> IssueAnalysis:
        """Deterministic fallback classification when LLM inference is unavailable."""
        lowered_labels = {label.lower() for label in issue.labels}
        combined_text = f"{issue.title} {issue.body}".lower()

        score = 0
        if lowered_labels & _BEGINNER_LABELS:
            score -= 2
        if lowered_labels & _ADVANCED_LABELS:
            score += 2
        if len(relevant_files) >= 4:
            score += 2
        elif len(relevant_files) <= 1:
            score -= 1
        if any(
            kw in combined_text for kw in ("refactor", "migration", "architecture", "async", "race")
        ):
            score += 2
        if any(kw in combined_text for kw in ("typo", "readme", "docs", "validation", "test")):
            score -= 1
        if issue.comments_count >= 6:
            score += 1

        if score <= -1:
            difficulty = DifficultyLevel.BEGINNER
            complexity = "Low"
            rationale = (
                "The issue appears scoped to a small area with limited cross-module complexity."
            )
            starting_point = (
                "Review the relevant file(s), reproduce the behaviour locally, and add a unit test."
            )
        elif score >= 2:
            difficulty = DifficultyLevel.ADVANCED
            complexity = "High"
            rationale = "The issue touches multiple modules or architectural/concurrency concerns."
            starting_point = (
                "Trace the affected components across modules and review existing design patterns "
                "before modifying code."
            )
        else:
            difficulty = DifficultyLevel.INTERMEDIATE
            complexity = "Medium"
            rationale = (
                "The issue requires understanding existing module interactions and edge cases."
            )
            starting_point = (
                "Inspect the relevant files and trace how data flows through "
                "the affected functions."
            )

        skills = ["Git", "Unit testing"]
        if any(f.endswith(".py") for f in relevant_files) or "python" in combined_text:
            skills.insert(0, "Python")
        if any(f.endswith((".ts", ".tsx", ".js", ".jsx")) for f in relevant_files):
            skills.insert(0, "JavaScript/TypeScript")
        if "doc" in combined_text or "readme" in combined_text:
            skills.append("Documentation")

        return IssueAnalysis(
            issue_number=issue.number,
            title=issue.title,
            url=issue.url,
            difficulty=difficulty,
            estimated_complexity=complexity,
            required_skills=skills,
            relevant_files=relevant_files,
            rationale=rationale,
            suggested_starting_point=starting_point,
            labels=issue.labels,
        )
