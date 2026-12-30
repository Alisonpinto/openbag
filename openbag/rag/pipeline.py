"""RAG indexing and context assembly pipeline."""

from __future__ import annotations

from collections.abc import Iterator

from pydantic import BaseModel

from openbag.llm import LLMProvider, OllamaClient, build_codebase_qa_prompt
from openbag.rag.retriever import RepositoryRetriever
from openbag.repository.chunker import CodeChunk
from openbag.vectorstore.chroma import StoredMatch, sanitize_collection_name


class IndexResult(BaseModel):
    """Summary of a repository indexing run."""

    repo_name: str
    collection_name: str
    chunks_indexed: int


class RAGAnswer(BaseModel):
    """Generated answer paired with the retrieved source chunks."""

    question: str
    repo_name: str
    answer: str
    matches: list[StoredMatch]


class RAGPipeline:
    """Coordinates repository indexing and context retrieval."""

    def __init__(self, retriever: RepositoryRetriever | None = None) -> None:
        self.retriever = retriever or RepositoryRetriever()

    def index_repository(
        self,
        repo_name: str,
        chunks: list[CodeChunk],
        reset: bool = True,
    ) -> IndexResult:
        """Index a repository's chunks into ChromaDB."""
        count = self.retriever.index_chunks(repo_name, chunks, reset=reset)
        return IndexResult(
            repo_name=repo_name,
            collection_name=sanitize_collection_name(repo_name),
            chunks_indexed=count,
        )

    def retrieve_context(
        self,
        repo_name: str,
        query: str,
        top_k: int | None = None,
    ) -> list[StoredMatch]:
        """Retrieve ranked code chunks matching a query."""
        return self.retriever.retrieve(repo_name, query, top_k=top_k)

    def answer_question(
        self,
        repo_name: str,
        question: str,
        llm: LLMProvider | None = None,
        top_k: int | None = None,
    ) -> RAGAnswer:
        """Retrieve repository context and synthesize an answer using an LLM."""
        matches = self.retrieve_context(repo_name, question, top_k=top_k)
        if not matches:
            return RAGAnswer(
                question=question,
                repo_name=repo_name,
                answer=(
                    f"No relevant context was found in the indexed repository `{repo_name}`. "
                    "Try indexing first with `openbag analyse .` or rephrasing your question."
                ),
                matches=[],
            )
        context = self.format_context(matches)
        system_prompt, user_prompt = build_codebase_qa_prompt(question, context, repo_name)
        provider = llm or OllamaClient()
        answer = provider.generate(user_prompt, system_prompt=system_prompt)
        return RAGAnswer(
            question=question,
            repo_name=repo_name,
            answer=answer,
            matches=matches,
        )

    def stream_answer_question(
        self,
        repo_name: str,
        question: str,
        llm: LLMProvider | None = None,
        top_k: int | None = None,
    ) -> tuple[list[StoredMatch], Iterator[str]]:
        """Retrieve repository context and stream an LLM answer incrementally."""
        matches = self.retrieve_context(repo_name, question, top_k=top_k)
        if not matches:
            empty_msg = (
                f"No relevant context was found in the indexed repository `{repo_name}`. "
                "Try indexing first with `openbag analyse .` or rephrasing your question."
            )
            return [], iter([empty_msg])

        context = self.format_context(matches)
        system_prompt, user_prompt = build_codebase_qa_prompt(question, context, repo_name)
        provider = llm or OllamaClient()
        stream_fn = getattr(provider, "stream_generate", None)
        if callable(stream_fn):
            return matches, stream_fn(user_prompt, system_prompt=system_prompt)
        return matches, iter([provider.generate(user_prompt, system_prompt=system_prompt)])

    @staticmethod
    def format_context(matches: list[StoredMatch]) -> str:
        """Format retrieved chunks into a prompt-ready context block."""
        if not matches:
            return ""
        sections: list[str] = []
        for match in matches:
            header = f"File: {match.file_path} (lines {match.start_line}-{match.end_line})"
            if match.symbol_name:
                header += f" [{match.symbol_kind or 'symbol'}: {match.symbol_name}]"
            sections.append(f"{header}\n```{match.language}\n{match.content}\n```")
        return "\n\n".join(sections)
