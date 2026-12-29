"""Tests for Ollama LLM client, prompts, and RAG answer synthesis."""

from __future__ import annotations

import httpx
import pytest

from openbag.llm import LLMError, OllamaClient, build_codebase_qa_prompt
from openbag.rag import RAGPipeline, RepositoryRetriever
from openbag.repository import CodeChunk
from openbag.vectorstore import ChromaVectorStore


class _FakeEmbedder:
    """Minimal deterministic embedder for offline RAG tests."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        lowered = query.lower()
        return [float(lowered.count("auth")), float(lowered.count("token")), 0.1]


def test_build_codebase_qa_prompt() -> None:
    """Prompt builder includes repository name, context, and question."""
    system_prompt, user_prompt = build_codebase_qa_prompt(
        question="How does auth work?",
        context="File: auth.py (lines 1-5)\n```python\ndef login(): pass\n```",
        repo_name="octocat/Hello-World",
    )

    assert "cite relevant file paths" in system_prompt
    assert "octocat/Hello-World" in user_prompt
    assert "auth.py" in user_prompt
    assert "How does auth work?" in user_prompt


def test_ollama_client_generate_and_availability() -> None:
    """OllamaClient parses chat responses and checks /api/tags availability."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": []})
        if request.url.path == "/api/chat":
            return httpx.Response(
                200,
                json={"message": {"role": "assistant", "content": "See `app.py:1-5`."}},
            )
        return httpx.Response(404)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    ollama = OllamaClient(
        base_url="http://localhost:11434", model="llama3.2", http_client=http_client
    )

    assert ollama.is_available() is True
    reply = ollama.generate("Where is app?", system_prompt="Be concise.")
    assert reply == "See `app.py:1-5`."


def test_ollama_client_error_handling() -> None:
    """OllamaClient raises clear LLMError messages for connection, 404, and empty output."""

    def connect_error_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    offline_client = OllamaClient(
        http_client=httpx.Client(transport=httpx.MockTransport(connect_error_handler))
    )
    assert offline_client.is_available() is False
    with pytest.raises(LLMError, match="Cannot connect to Ollama"):
        offline_client.generate("hello")

    def missing_model_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model not found"}, request=request)

    missing_client = OllamaClient(
        model="missing-model",
        http_client=httpx.Client(transport=httpx.MockTransport(missing_model_handler)),
    )
    with pytest.raises(LLMError, match="ollama pull missing-model"):
        missing_client.generate("hello")

    def empty_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"content": "   "}}, request=request)

    empty_client = OllamaClient(
        http_client=httpx.Client(transport=httpx.MockTransport(empty_handler))
    )
    with pytest.raises(LLMError, match="empty response"):
        empty_client.generate("hello")


def test_rag_pipeline_answer_question() -> None:
    """RAGPipeline retrieves chunks and synthesizes an answer via LLMProvider."""

    class FakeLLM:
        def __init__(self) -> None:
            self.last_prompt = ""

        def generate(self, prompt: str, system_prompt: str | None = None) -> str:
            self.last_prompt = prompt
            return "Auth is handled in `auth.py:1-10`."

    pipeline = RAGPipeline(
        retriever=RepositoryRetriever(
            embedder=_FakeEmbedder(),
            vector_store=ChromaVectorStore(ephemeral=True),
        )
    )
    pipeline.index_repository(
        "demo/repo",
        [
            CodeChunk(
                chunk_id="auth.py:1-10:0",
                file_path="auth.py",
                language="python",
                content="def verify_token(): return True",
                start_line=1,
                end_line=10,
                symbol_name="verify_token",
                symbol_kind="function",
            )
        ],
    )

    fake_llm = FakeLLM()
    result = pipeline.answer_question("demo/repo", "How is auth handled?", llm=fake_llm, top_k=1)

    assert "auth.py:1-10" in result.answer
    assert "verify_token" in fake_llm.last_prompt
    assert len(result.matches) == 1
