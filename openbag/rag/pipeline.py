"""RAG indexing and context assembly pipeline."""

from __future__ import annotations

from pydantic import BaseModel

from openbag.rag.retriever import RepositoryRetriever
from openbag.repository.chunker import CodeChunk
from openbag.vectorstore.chroma import StoredMatch, sanitize_collection_name


class IndexResult(BaseModel):
    """Summary of a repository indexing run."""

    repo_name: str
    collection_name: str
    chunks_indexed: int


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
