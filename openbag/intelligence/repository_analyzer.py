"""Repository intelligence: architecture explanation, symbol explanation, and Q&A."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from pydantic import BaseModel, Field

from openbag.github.issues import GitHubIssue
from openbag.intelligence.architecture_mapper import ArchitectureMapper, ArchitectureReport
from openbag.intelligence.issue_guidance import IssueGuidance, IssueGuidanceGenerator
from openbag.intelligence.onboarding import OnboardingGenerator, OnboardingGuide
from openbag.intelligence.technology_detector import TechnologyDetector, TechnologySummary
from openbag.llm import LLMError, LLMProvider, OllamaClient
from openbag.rag import ConversationManager, RAGPipeline, build_verified_citations
from openbag.repository import CodeChunk, LoadedFile
from openbag.vectorstore import StoredMatch


class FileReference(BaseModel):
    """A source file and line-range citation."""

    file_path: str
    start_line: int
    end_line: int
    symbol_name: str | None = None
    symbol_kind: str | None = None

    def format_location(self) -> str:
        """Format as `path:start-end`."""
        return f"{self.file_path}:{self.start_line}-{self.end_line}"


class ArchitectureSummary(BaseModel):
    """High-level structural and AI-synthesized overview of a repository."""

    repo_name: str
    total_files: int
    languages: dict[str, int] = Field(default_factory=dict)
    top_directories: list[str] = Field(default_factory=list)
    key_symbols: list[str] = Field(default_factory=list)
    overview: str
    references: list[FileReference] = Field(default_factory=list)


class RepositoryAnswer(BaseModel):
    """Contextual Q&A or symbol explanation with deduplicated file references."""

    question: str
    repo_name: str
    answer: str
    references: list[FileReference] = Field(default_factory=list)


class RepositoryAnalyzer:
    """High-level repository understanding built on RAG + LLM."""

    def __init__(
        self,
        pipeline: RAGPipeline | None = None,
        llm: LLMProvider | None = None,
    ) -> None:
        self.pipeline = pipeline or RAGPipeline()
        self.llm = llm or OllamaClient()

    @staticmethod
    def extract_references(matches: list[StoredMatch]) -> list[FileReference]:
        """Convert retrieved vector matches into deduplicated, verified file references."""
        return [
            FileReference(
                file_path=cit.file_path,
                start_line=cit.start_line,
                end_line=cit.end_line or cit.start_line,
                symbol_name=cit.symbol_name,
                symbol_kind=cit.symbol_kind,
            )
            for cit in build_verified_citations(matches)
        ]

    def ask_repository(
        self,
        repo_name: str,
        question: str,
        top_k: int | None = None,
        conversation: ConversationManager | None = None,
    ) -> RepositoryAnswer:
        """Answer a natural-language question about an indexed repository."""
        rag_answer = self.pipeline.answer_question(
            repo_name=repo_name,
            question=question,
            llm=self.llm,
            top_k=top_k,
            conversation=conversation,
        )
        return RepositoryAnswer(
            question=question,
            repo_name=repo_name,
            answer=rag_answer.answer,
            references=self.extract_references(rag_answer.matches),
        )

    def stream_ask_repository(
        self,
        repo_name: str,
        question: str,
        top_k: int | None = None,
        conversation: ConversationManager | None = None,
    ) -> tuple[list[FileReference], Iterator[str]]:
        """Stream an answer to a repository question along with deduplicated references."""
        matches, token_stream = self.pipeline.stream_answer_question(
            repo_name=repo_name,
            question=question,
            llm=self.llm,
            top_k=top_k,
            conversation=conversation,
        )
        return self.extract_references(matches), token_stream

    def explain_symbol(
        self,
        repo_name: str,
        symbol_name: str,
        top_k: int | None = None,
    ) -> RepositoryAnswer:
        """Explain a specific function or class in the repository."""
        question = (
            f"Explain the function or class `{symbol_name}`: its purpose, parameters or "
            "attributes, return values, and how it fits into the codebase."
        )
        return self.ask_repository(repo_name=repo_name, question=question, top_k=top_k)

    @staticmethod
    def analyze_technologies(
        repo_name: str,
        loaded_files: list[LoadedFile],
        all_file_paths: list[str] | None = None,
    ) -> TechnologySummary:
        """Detect languages, frameworks, dependencies, package managers, and build tools."""
        return TechnologyDetector().detect(
            repo_name=repo_name,
            loaded_files=loaded_files,
            all_file_paths=all_file_paths,
        )

    def find_relevant_files(
        self,
        repo_name: str,
        topic: str,
        top_k: int | None = None,
    ) -> list[FileReference]:
        """Identify source files relevant to a feature or topic."""
        matches = self.pipeline.retrieve_context(repo_name=repo_name, query=topic, top_k=top_k)
        return self.extract_references(matches)

    def explain_architecture(
        self,
        repo_name: str,
        loaded_files: list[LoadedFile],
        chunks: list[CodeChunk],
        top_k: int = 8,
    ) -> ArchitectureSummary:
        """Generate a structural and LLM-assisted architecture overview."""
        lang_counts = dict(
            Counter(f.language for f in loaded_files if f.language != "unknown").most_common()
        )
        dirs = sorted({Path(f.path).parts[0] for f in loaded_files if len(Path(f.path).parts) > 1})
        key_symbols = []
        seen_symbols: set[str] = set()
        for chunk in chunks:
            if chunk.symbol_name and chunk.symbol_name not in seen_symbols:
                seen_symbols.add(chunk.symbol_name)
                key_symbols.append(f"{chunk.symbol_name} ({chunk.file_path})")
                if len(key_symbols) >= 12:
                    break

        matches = self.pipeline.retrieve_context(
            repo_name=repo_name,
            query="project architecture entry point main modules configuration",
            top_k=top_k,
        )
        references = self.extract_references(matches)
        context = self.pipeline.format_context(matches)

        structural_summary = (
            f"Repository `{repo_name}` contains {len(loaded_files)} processed files across "
            f"directories: {', '.join(dirs) or '(root only)'}."
        )
        prompt = (
            f"Repository: {repo_name}\n"
            f"Total files: {len(loaded_files)}\n"
            f"Languages: {lang_counts}\n"
            f"Top directories: {dirs}\n"
            f"Key symbols: {key_symbols}\n\n"
            f"Context:\n{context}\n\n"
            "Summarize the project architecture, main modules, and how components interact. "
            "Cite specific file paths."
        )
        system_prompt = (
            "You are OpenBag, an expert software architect. Provide a concise, structured "
            "overview of the repository architecture citing actual file paths."
        )

        try:
            overview = self.llm.generate(prompt, system_prompt=system_prompt)
        except LLMError:
            overview = (
                f"{structural_summary}\n"
                "Start Ollama (`ollama serve`) for an AI-generated architectural narrative."
            )

        return ArchitectureSummary(
            repo_name=repo_name,
            total_files=len(loaded_files),
            languages=lang_counts,
            top_directories=dirs,
            key_symbols=key_symbols,
            overview=overview,
            references=references,
        )

    def generate_architecture_report(
        self,
        repo_name: str,
        loaded_files: list[LoadedFile],
        all_file_paths: list[str] | None = None,
        depth: int = 3,
        max_nodes: int = 25,
        include_llm_overview: bool = False,
    ) -> ArchitectureReport:
        """Build a full static architecture map, optionally enriched with an LLM summary."""
        mapper = ArchitectureMapper()
        report = mapper.build_report(
            repo_name=repo_name,
            loaded_files=loaded_files,
            all_file_paths=all_file_paths,
            depth=depth,
            max_nodes=max_nodes,
        )
        if include_llm_overview and loaded_files:
            prompt = (
                f"Repository: {repo_name}\n"
                f"Entry points: {[ep.target for ep in report.entry_points]}\n"
                f"Important modules: {[m.path for m in report.important_modules[:10]]}\n"
                f"Frameworks: {[f.name for f in report.technologies.frameworks]}\n\n"
                "Provide a concise 2-3 sentence architectural overview."
            )
            try:
                report = report.model_copy(
                    update={
                        "overview": self.llm.generate(
                            prompt,
                            system_prompt="Summarize the repository architecture concisely.",
                        )
                    }
                )
            except LLMError:
                pass
        return report

    def generate_onboarding_guide(
        self,
        repo_name: str,
        loaded_files: list[LoadedFile],
        all_file_paths: list[str] | None = None,
        use_llm: bool = False,
    ) -> OnboardingGuide:
        """Build a contributor onboarding guide grounded in repository evidence."""
        return OnboardingGenerator().generate(
            repo_name=repo_name,
            loaded_files=loaded_files,
            all_file_paths=all_file_paths,
            llm=self.llm,
            use_llm=use_llm,
        )

    def explain_issue_guidance(
        self,
        repo_name: str,
        issue: GitHubIssue,
        loaded_files: list[LoadedFile] | None = None,
        use_llm: bool = True,
    ) -> IssueGuidance:
        """Generate detailed, grounded guidance for a GitHub issue."""
        return IssueGuidanceGenerator(pipeline=self.pipeline, llm=self.llm).generate(
            repo_name=repo_name,
            issue=issue,
            loaded_files=loaded_files,
            use_llm=use_llm,
        )
