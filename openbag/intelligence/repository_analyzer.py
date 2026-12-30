"""Repository intelligence: architecture explanation, symbol explanation, and Q&A."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from pydantic import BaseModel, Field

from openbag.llm import LLMError, LLMProvider, OllamaClient
from openbag.rag import ConversationManager, RAGPipeline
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
        """Convert retrieved vector matches into deduplicated file references."""
        seen: set[tuple[str, int, int, str | None]] = set()
        refs: list[FileReference] = []
        for match in matches:
            key = (match.file_path, match.start_line, match.end_line, match.symbol_name)
            if key in seen:
                continue
            seen.add(key)
            refs.append(
                FileReference(
                    file_path=match.file_path,
                    start_line=match.start_line,
                    end_line=match.end_line,
                    symbol_name=match.symbol_name,
                    symbol_kind=match.symbol_kind,
                )
            )
        return refs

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
