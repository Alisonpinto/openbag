"""Detailed, evidence-grounded implementation guidance for GitHub issues."""

from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import BaseModel, Field

from openbag.config import DifficultyLevel
from openbag.github.issues import GitHubIssue
from openbag.intelligence.issue_classifier import IssueAnalysis, IssueClassifier
from openbag.intelligence.technology_detector import TechnologyDetector
from openbag.llm import LLMError, LLMProvider, OllamaClient
from openbag.rag import RAGPipeline
from openbag.repository import LoadedFile, parse_file
from openbag.vectorstore import StoredMatch

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]{3,}")


class IssueExplanation(BaseModel):
    """Beginner-friendly explanation of a GitHub issue."""

    summary: str
    current_behavior: str
    expected_behavior: str
    why_it_matters: str
    source: str  # "ai" or "deterministic"


class RelevantFile(BaseModel):
    """A verified repository file relevant to the issue."""

    path: str
    reason: str
    symbols: list[str] = Field(default_factory=list)
    line_range: str | None = None
    relevance_score: float = 0.0


class RelevantSymbol(BaseModel):
    """A function, class, or section extracted from repository source files."""

    name: str
    kind: str
    file_path: str
    line_range: str
    reason: str


class RequiredSkill(BaseModel):
    """A required or helpful skill for resolving the issue."""

    name: str
    level: str  # "required" or "helpful"
    reason: str


class ImplementationStep(BaseModel):
    """A practical, non-destructive implementation step."""

    step_number: int
    action: str
    target: str | None = None
    status: str = "suggested"


class TestSuggestion(BaseModel):
    """A suggested test case grounded in existing repository tests."""

    description: str
    category: str  # "normal", "edge_case", "error_handling", "regression"
    target_file: str
    is_existing_file: bool


class IssueGuidance(BaseModel):
    """Complete, evidence-backed guidance report for a GitHub issue."""

    issue_number: int
    title: str
    state: str = "open"
    url: str = ""
    difficulty: DifficultyLevel
    estimated_complexity: str
    explanation: IssueExplanation
    relevant_files: list[RelevantFile] = Field(default_factory=list)
    relevant_symbols: list[RelevantSymbol] = Field(default_factory=list)
    required_skills: list[RequiredSkill] = Field(default_factory=list)
    implementation_plan: list[ImplementationStep] = Field(default_factory=list)
    test_suggestions: list[TestSuggestion] = Field(default_factory=list)
    existing_test_files: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)


def format_issue_guidance_markdown(guidance: IssueGuidance) -> str:
    """Render an `IssueGuidance` report as standalone Markdown."""
    lines: list[str] = [
        f"# Issue #{guidance.issue_number}: {guidance.title}",
        "",
        f"- **State**: {guidance.state}",
        f"- **Difficulty**: {guidance.difficulty.value.capitalize()} "
        f"({guidance.estimated_complexity} complexity)",
        f"- **URL**: {guidance.url or 'N/A'}",
        "",
        "## 1. Issue Explanation",
        "",
        f"**Summary** ({guidance.explanation.source}): {guidance.explanation.summary}",
        "",
        f"- **Current behavior**: {guidance.explanation.current_behavior}",
        f"- **Expected behavior**: {guidance.explanation.expected_behavior}",
        f"- **Why it matters**: {guidance.explanation.why_it_matters}",
        "",
        "## 2. Relevant Source Files",
        "",
    ]

    if guidance.relevant_files:
        for rf in guidance.relevant_files:
            loc = f":{rf.line_range}" if rf.line_range else ""
            syms = f" (symbols: {', '.join(rf.symbols)})" if rf.symbols else ""
            lines.append(
                f"- `{rf.path}{loc}` (score: {rf.relevance_score:.2f}){syms} — {rf.reason}"
            )
    else:
        lines.append("No matching repository files were identified.")

    lines.extend(["", "## 3. Likely Functions and Classes", ""])
    if guidance.relevant_symbols:
        for sym in guidance.relevant_symbols:
            lines.append(
                f"- `{sym.name}` ({sym.kind}) in `{sym.file_path}:{sym.line_range}` — {sym.reason}"
            )
    else:
        lines.append("No specific symbols were identified from available source files.")

    lines.extend(["", "## 4. Required & Helpful Skills", ""])
    for skill in guidance.required_skills:
        lines.append(f"- **{skill.name}** (`{skill.level}`): {skill.reason}")

    lines.extend(["", "## 5. Suggested Implementation Plan", ""])
    for step in guidance.implementation_plan:
        tgt = f" (`{step.target}`)" if step.target else ""
        lines.append(f"{step.step_number}. {step.action}{tgt} *[{step.status}]*")

    lines.extend(["", "## 6. Suggested Tests to Write", ""])
    if guidance.existing_test_files:
        existing_str = ", ".join(f"`{p}`" for p in guidance.existing_test_files[:5])
        lines.append(f"Existing related test files: {existing_str}")
        lines.append("")
    for test in guidance.test_suggestions:
        origin = "existing" if test.is_existing_file else "proposed new file"
        lines.append(f"- **[{test.category}]** `{test.target_file}` ({origin}): {test.description}")

    lines.extend(["", "## 7. Warnings & Uncertainties", ""])
    if guidance.uncertainties:
        for item in guidance.uncertainties:
            lines.append(f"- {item}")
    else:
        lines.append("- None reported.")

    return "\n".join(lines) + "\n"


class IssueGuidanceGenerator:
    """Generates beginner-friendly, evidence-grounded guidance for a GitHub issue."""

    def __init__(
        self,
        pipeline: RAGPipeline | None = None,
        llm: LLMProvider | None = None,
    ) -> None:
        self.pipeline = pipeline or RAGPipeline()
        self.llm = llm or OllamaClient()

    def generate(
        self,
        repo_name: str,
        issue: GitHubIssue,
        loaded_files: list[LoadedFile] | None = None,
        use_llm: bool = True,
        top_k: int = 6,
    ) -> IssueGuidance:
        """Produce structured `IssueGuidance` using issue metadata, RAG, and AST symbols."""
        files = loaded_files or []
        file_map = {lf.path: lf for lf in files}
        existing_paths = set(file_map.keys())

        classifier = IssueClassifier(pipeline=self.pipeline, llm=self.llm)
        analysis = (
            classifier.classify_issue(repo_name, issue, top_k=top_k)
            if use_llm
            else classifier._heuristic_classify(issue, [])
        )

        search_query = f"{issue.title}\n{issue.body[:600]}"
        matches = self.pipeline.retrieve_context(repo_name, search_query, top_k=top_k)

        uncertainties = self._collect_uncertainties(repo_name, issue, matches, files)
        relevant_files = self._identify_relevant_files(
            issue,
            matches,
            files,
            existing_paths,
        )
        relevant_symbols = self._identify_relevant_symbols(
            issue,
            matches,
            file_map,
            relevant_files,
        )
        existing_tests = self._find_existing_test_files(files, relevant_files)
        required_skills = self._extract_required_skills(issue, analysis, relevant_files, files)
        explanation = self._build_explanation(
            repo_name,
            issue,
            matches,
            relevant_files,
            use_llm=use_llm,
        )
        plan = self._build_implementation_plan(
            issue,
            relevant_files,
            relevant_symbols,
            existing_tests,
        )
        test_suggestions = self._build_test_suggestions(
            issue,
            relevant_files,
            existing_tests,
        )

        return IssueGuidance(
            issue_number=issue.number,
            title=issue.title,
            state=issue.state,
            url=issue.url,
            difficulty=analysis.difficulty,
            estimated_complexity=analysis.estimated_complexity,
            explanation=explanation,
            relevant_files=relevant_files,
            relevant_symbols=relevant_symbols,
            required_skills=required_skills,
            implementation_plan=plan,
            test_suggestions=test_suggestions,
            existing_test_files=existing_tests,
            uncertainties=uncertainties,
        )

    def _collect_uncertainties(
        self,
        repo_name: str,
        issue: GitHubIssue,
        matches: list[StoredMatch],
        files: list[LoadedFile],
    ) -> list[str]:
        notes: list[str] = []
        if issue.is_pull_request:
            notes.append(f"#{issue.number} is a pull request rather than a standard issue.")
        if issue.state.lower() != "open":
            notes.append(f"This issue is currently '{issue.state}', not open.")
        if not issue.body.strip():
            notes.append(
                "The issue description is empty; guidance relies on the title, labels, and code."
            )
        if self.pipeline.retriever.index_size(repo_name) == 0:
            notes.append(
                "Repository is not indexed in ChromaDB; run `openbag analyse .` "
                "for semantic code matching."
            )
        if not matches and not files:
            notes.append("No repository source files were available for inspection.")
        elif not matches:
            notes.append("No matching code chunks were retrieved from the vector index.")
        return notes

    @staticmethod
    def _identify_relevant_files(
        issue: GitHubIssue,
        matches: list[StoredMatch],
        files: list[LoadedFile],
        existing_paths: set[str],
    ) -> list[RelevantFile]:
        by_path: dict[str, RelevantFile] = {}
        for match in matches:
            if existing_paths and match.file_path not in existing_paths:
                continue
            score = round(max(0.0, 1.0 - min(1.0, match.distance / 2.0)), 2)
            entry = by_path.get(match.file_path)
            line_str = f"{match.start_line}-{match.end_line}"
            if entry is None:
                by_path[match.file_path] = RelevantFile(
                    path=match.file_path,
                    reason="Matched issue description via semantic repository retrieval.",
                    symbols=[match.symbol_name] if match.symbol_name else [],
                    line_range=line_str,
                    relevance_score=score,
                )
            else:
                if match.symbol_name and match.symbol_name not in entry.symbols:
                    entry.symbols.append(match.symbol_name)
                if score > entry.relevance_score:
                    entry.relevance_score = score

        # Supplement with direct filename/token matches from actual loaded files
        issue_tokens = set(_TOKEN_RE.findall(f"{issue.title} {issue.body}".lower()))
        for lf in files:
            if lf.path in by_path:
                continue
            stem = Path(lf.path).stem.lower()
            if len(stem) >= 4 and stem in issue_tokens:
                by_path[lf.path] = RelevantFile(
                    path=lf.path,
                    reason=f"Filename '{Path(lf.path).name}' is referenced in the issue.",
                    relevance_score=0.65,
                )

        ranked = sorted(by_path.values(), key=lambda f: -f.relevance_score)
        return ranked[:8]

    @staticmethod
    def _identify_relevant_symbols(
        issue: GitHubIssue,
        matches: list[StoredMatch],
        file_map: dict[str, LoadedFile],
        relevant_files: list[RelevantFile],
    ) -> list[RelevantSymbol]:
        symbols: list[RelevantSymbol] = []
        seen: set[tuple[str, str]] = set()
        issue_tokens = set(_TOKEN_RE.findall(f"{issue.title} {issue.body}".lower()))

        for match in matches:
            if match.symbol_name:
                key = (match.file_path, match.symbol_name)
                if key not in seen:
                    seen.add(key)
                    symbols.append(
                        RelevantSymbol(
                            name=match.symbol_name,
                            kind=match.symbol_kind or "symbol",
                            file_path=match.file_path,
                            line_range=f"{match.start_line}-{match.end_line}",
                            reason="Retrieved in top code context matching the issue.",
                        )
                    )

        for rf in relevant_files[:4]:
            lf = file_map.get(rf.path)
            if lf is None:
                continue
            parsed = parse_file(lf)
            for sym in parsed.symbols:
                key = (lf.path, sym.name)
                if key in seen:
                    continue
                if sym.name.lower() in issue_tokens or len(symbols) < 6:
                    seen.add(key)
                    symbols.append(
                        RelevantSymbol(
                            name=sym.name,
                            kind=sym.kind,
                            file_path=lf.path,
                            line_range=f"{sym.start_line}-{sym.end_line}",
                            reason=f"Defined in relevant file `{lf.path}`.",
                        )
                    )
                if len(symbols) >= 10:
                    break

        return symbols[:10]

    @staticmethod
    def _find_existing_test_files(
        files: list[LoadedFile],
        relevant_files: list[RelevantFile],
    ) -> list[str]:
        test_files = [
            lf.path
            for lf in files
            if "tests/" in lf.path.lower() or Path(lf.path).name.lower().startswith("test_")
        ]
        if not test_files:
            return []

        rel_stems = {Path(rf.path).stem.lower() for rf in relevant_files}
        prioritized = [
            tf
            for tf in test_files
            if any(stem in tf.lower() for stem in rel_stems if len(stem) >= 3)
        ]
        for tf in test_files:
            if tf not in prioritized:
                prioritized.append(tf)
        return prioritized[:6]

    @staticmethod
    def _extract_required_skills(
        issue: GitHubIssue,
        analysis: IssueAnalysis,
        relevant_files: list[RelevantFile],
        files: list[LoadedFile],
    ) -> list[RequiredSkill]:
        skills: list[RequiredSkill] = []
        seen: set[str] = set()

        def _add(name: str, level: str, reason: str) -> None:
            if name.lower() not in seen:
                seen.add(name.lower())
                skills.append(RequiredSkill(name=name, level=level, reason=reason))

        for skill_name in analysis.required_skills:
            _add(skill_name, "required", "Identified from issue requirements and code context.")

        if files:
            tech = TechnologyDetector().detect("repo", files)
            for fw in tech.frameworks[:4]:
                _add(fw.name, "helpful", f"Used in repository ({fw.evidence}).")

        if any(rf.path.endswith(".py") for rf in relevant_files):
            _add("Python", "required", "Relevant source files are written in Python.")
        if any(rf.path.endswith((".ts", ".tsx", ".js", ".jsx")) for rf in relevant_files):
            _add("TypeScript / JavaScript", "required", "Relevant files are JS/TS modules.")

        _add("Git & GitHub", "required", "Needed for branching, committing, and opening a PR.")
        _add("Unit testing", "helpful", "Needed to verify changes and prevent regressions.")
        return skills

    def _build_explanation(
        self,
        repo_name: str,
        issue: GitHubIssue,
        matches: list[StoredMatch],
        relevant_files: list[RelevantFile],
        use_llm: bool,
    ) -> IssueExplanation:
        if use_llm:
            context = self.pipeline.format_context(matches) or "No indexed code chunks available."
            file_list = ", ".join(rf.path for rf in relevant_files) or "None"
            prompt = (
                f"Repository: {repo_name}\n"
                f"Issue #{issue.number}: {issue.title}\n"
                f"Labels: {', '.join(issue.labels) or 'None'}\n"
                f"Description:\n{issue.body[:1200] or 'Empty'}\n\n"
                f"Verified Relevant Files: {file_list}\n"
                f"Retrieved Code Context:\n{context}\n\n"
                "Explain this issue for a newcomer in JSON with keys: "
                "summary, current_behavior, expected_behavior, why_it_matters. "
                "Do not invent files or symbols not listed above."
            )
            try:
                raw = self.llm.generate(
                    prompt,
                    system_prompt=(
                        "You are OpenBag. Explain the GitHub issue clearly in simple language "
                        "using ONLY provided facts. Respond with valid JSON."
                    ),
                )
                match = _JSON_FENCE_RE.search(raw)
                data = json.loads(match.group(1) if match else raw.strip())
                if isinstance(data, dict) and data.get("summary"):
                    return IssueExplanation(
                        summary=str(data.get("summary", "")).strip(),
                        current_behavior=str(data.get("current_behavior", "")).strip()
                        or "See issue description.",
                        expected_behavior=str(data.get("expected_behavior", "")).strip()
                        or "Resolve the reported behavior.",
                        why_it_matters=str(data.get("why_it_matters", "")).strip()
                        or "Improves repository reliability and contributor experience.",
                        source="ai",
                    )
            except (LLMError, ValueError, KeyError):
                pass

        # Deterministic fallback
        body_excerpt = (
            issue.body.strip().splitlines()[0][:200]
            if issue.body.strip()
            else "No detailed description was provided in the issue."
        )
        file_hint = (
            f" Likely areas include {', '.join(f'`{rf.path}`' for rf in relevant_files[:3])}."
            if relevant_files
            else ""
        )
        return IssueExplanation(
            summary=(
                f"Issue #{issue.number} ('{issue.title}') asks to address: "
                f"{body_excerpt}.{file_hint}"
            ),
            current_behavior=body_excerpt,
            expected_behavior=(
                "The affected behavior should match the requirements described in the issue "
                "with passing tests."
            ),
            why_it_matters=(
                "Resolving this issue improves project correctness or usability for users."
            ),
            source="deterministic",
        )

    @staticmethod
    def _build_implementation_plan(
        issue: GitHubIssue,
        relevant_files: list[RelevantFile],
        relevant_symbols: list[RelevantSymbol],
        existing_tests: list[str],
    ) -> list[ImplementationStep]:
        steps: list[ImplementationStep] = [
            ImplementationStep(
                step_number=1,
                action=f"Read issue #{issue.number} and its discussion comments to confirm scope.",
            )
        ]
        if relevant_files:
            steps.append(
                ImplementationStep(
                    step_number=len(steps) + 1,
                    action=(
                        "Inspect the most relevant source file(s) to understand current behavior."
                    ),
                    target=relevant_files[0].path,
                )
            )
        if relevant_symbols:
            sym = relevant_symbols[0]
            steps.append(
                ImplementationStep(
                    step_number=len(steps) + 1,
                    action=f"Review `{sym.name}` ({sym.kind}) and its callers.",
                    target=f"{sym.file_path}:{sym.line_range}",
                )
            )
        if existing_tests:
            steps.append(
                ImplementationStep(
                    step_number=len(steps) + 1,
                    action="Review existing tests to see how this area is verified.",
                    target=existing_tests[0],
                )
            )
        steps.append(
            ImplementationStep(
                step_number=len(steps) + 1,
                action="Implement the minimal targeted change without breaking existing behavior.",
            )
        )
        steps.append(
            ImplementationStep(
                step_number=len(steps) + 1,
                action=(
                    "Add or update unit tests covering normal, edge, and error cases, "
                    "then run the test suite."
                ),
            )
        )
        return steps

    @staticmethod
    def _build_test_suggestions(
        issue: GitHubIssue,
        relevant_files: list[RelevantFile],
        existing_tests: list[str],
    ) -> list[TestSuggestion]:
        if existing_tests:
            target = existing_tests[0]
            is_existing = True
        else:
            target = "tests/test_issue_fix.py"
            is_existing = False

        return [
            TestSuggestion(
                description=(
                    f"Verify expected behavior for issue #{issue.number} ('{issue.title}')."
                ),
                category="normal",
                target_file=target,
                is_existing_file=is_existing,
            ),
            TestSuggestion(
                description="Test boundary inputs, empty values, or missing optional fields.",
                category="edge_case",
                target_file=target,
                is_existing_file=is_existing,
            ),
            TestSuggestion(
                description="Verify graceful error handling when invalid inputs or failures occur.",
                category="error_handling",
                target_file=target,
                is_existing_file=is_existing,
            ),
            TestSuggestion(
                description="Run existing suite to confirm no regressions in related modules.",
                category="regression",
                target_file=existing_tests[0] if existing_tests else target,
                is_existing_file=bool(existing_tests),
            ),
        ]
