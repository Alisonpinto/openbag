"""RAG indexing and context assembly pipeline."""

from __future__ import annotations

from collections.abc import Iterator

from pydantic import BaseModel, Field

from openbag.llm import LLMProvider, OllamaClient, build_codebase_qa_prompt
from openbag.rag.citations import Citation, validate_answer_citations
from openbag.rag.conversation import ConversationManager
from openbag.rag.retriever import RepositoryRetriever
from openbag.repository.chunker import CodeChunk
from openbag.vectorstore.chroma import StoredMatch, sanitize_collection_name


class IndexResult(BaseModel):
    """Summary of a repository indexing run."""

    repo_name: str
    collection_name: str
    chunks_indexed: int


class RAGAnswer(BaseModel):
    """Generated answer paired with retrieved source chunks and validated citations."""

    question: str
    repo_name: str
    answer: str
    matches: list[StoredMatch]
    verified_citations: list[Citation] = Field(default_factory=list)
    unsupported_citations: list[Citation] = Field(default_factory=list)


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
    def _build_retrieval_query(
        question: str,
        conversation: ConversationManager | None,
    ) -> str:
        """Anchor follow-up retrieval with the previous user question when available."""
        if conversation is None:
            return question
        prev_user = conversation.last_user_message()
        if prev_user and prev_user != question:
            return f"{prev_user}\n{question}"
        return question

    @staticmethod
    def _call_generate(
        provider: LLMProvider,
        user_prompt: str,
        system_prompt: str,
        history: list[dict[str, str]],
    ) -> str:
        if history:
            try:
                return provider.generate(
                    user_prompt,
                    system_prompt=system_prompt,
                    history=history,  # type: ignore[call-arg]
                )
            except TypeError:
                pass
        return provider.generate(user_prompt, system_prompt=system_prompt)

    def _insufficient_context_message(self, repo_name: str) -> str:
        """Distinguish an unindexed repo from an indexed repo with no relevant match."""
        if self.retriever.index_size(repo_name) == 0:
            return (
                f"Repository `{repo_name}` has not been indexed yet. "
                "Run `openbag analyse .` first to index it."
            )
        return (
            "I couldn't find enough information in the indexed repository to answer that "
            "confidently. Try asking a more specific question (for example, naming a module, "
            "file, or symbol) or re-index the repository with `openbag analyse .`."
        )

    def answer_question(
        self,
        repo_name: str,
        question: str,
        llm: LLMProvider | None = None,
        top_k: int | None = None,
        conversation: ConversationManager | None = None,
    ) -> RAGAnswer:
        """Retrieve repository context and synthesize a grounded, citation-validated answer."""
        retrieval_query = self._build_retrieval_query(question, conversation)
        matches = self.retrieve_context(repo_name, retrieval_query, top_k=top_k)
        if not matches:
            return RAGAnswer(
                question=question,
                repo_name=repo_name,
                answer=self._insufficient_context_message(repo_name),
                matches=[],
            )
        history = conversation.get_history() if conversation is not None else []
        context = self.format_context(matches)
        system_prompt, user_prompt = build_codebase_qa_prompt(question, context, repo_name)
        provider = llm or OllamaClient()
        raw_answer = self._call_generate(provider, user_prompt, system_prompt, history)
        validated_answer, verified, unsupported = validate_answer_citations(raw_answer, matches)
        if conversation is not None:
            conversation.add_user_message(question)
            conversation.add_assistant_message(validated_answer)
        return RAGAnswer(
            question=question,
            repo_name=repo_name,
            answer=validated_answer,
            matches=matches,
            verified_citations=verified,
            unsupported_citations=unsupported,
        )

    def stream_answer_question(
        self,
        repo_name: str,
        question: str,
        llm: LLMProvider | None = None,
        top_k: int | None = None,
        conversation: ConversationManager | None = None,
    ) -> tuple[list[StoredMatch], Iterator[str]]:
        """Retrieve repository context and stream an LLM answer incrementally."""
        retrieval_query = self._build_retrieval_query(question, conversation)
        matches = self.retrieve_context(repo_name, retrieval_query, top_k=top_k)
        if not matches:
            return [], iter([self._insufficient_context_message(repo_name)])

        history = conversation.get_history() if conversation is not None else []
        if conversation is not None:
            conversation.add_user_message(question)

        context = self.format_context(matches)
        system_prompt, user_prompt = build_codebase_qa_prompt(question, context, repo_name)
        provider = llm or OllamaClient()
        stream_fn = getattr(provider, "stream_generate", None)

        if callable(stream_fn):
            try:
                raw_stream = (
                    stream_fn(user_prompt, system_prompt=system_prompt, history=history)
                    if history
                    else stream_fn(user_prompt, system_prompt=system_prompt)
                )
            except TypeError:
                raw_stream = stream_fn(user_prompt, system_prompt=system_prompt)
        else:
            raw_stream = iter([self._call_generate(provider, user_prompt, system_prompt, history)])

        def _tracked_stream() -> Iterator[str]:
            collected: list[str] = []
            completed = False
            try:
                for token in raw_stream:
                    collected.append(token)
                    yield token
                completed = True
            finally:
                close_fn = getattr(raw_stream, "close", None)
                if callable(close_fn):
                    close_fn()
                if completed and conversation is not None:
                    full_answer = "".join(collected).strip()
                    if full_answer:
                        conversation.add_assistant_message(full_answer)

        return matches, _tracked_stream()

    @staticmethod
    def format_context(matches: list[StoredMatch]) -> str:
        """Format retrieved chunks with explicit file, line, and symbol metadata."""
        if not matches:
            return ""
        sections: list[str] = []
        for idx, match in enumerate(matches, start=1):
            lines = [
                f"[Context {idx}]",
                f"File: {match.file_path}",
                f"Lines: {match.start_line}-{match.end_line}",
                f"Language: {match.language}",
            ]
            if match.symbol_name:
                kind = match.symbol_kind or "symbol"
                lines.append(f"Symbol: {match.symbol_name} ({kind})")
            header = "\n".join(lines)
            sections.append(f"{header}\n```{match.language}\n{match.content}\n```")
        return "\n\n".join(sections)
