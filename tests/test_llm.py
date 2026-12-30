"""Tests for Ollama LLM client, model availability, prompts, and RAG answer synthesis."""

from __future__ import annotations

import json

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


def test_ollama_connection_model_availability_and_override() -> None:
    """OllamaClient checks connection, lists models, and sends the overridden model."""
    captured_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={"models": [{"name": "llama3.2:latest"}, {"name": "qwen2.5-coder:7b"}]},
            )
        if request.url.path == "/api/chat":
            payload = json.loads(request.content.decode("utf-8"))
            captured_models.append(payload["model"])
            return httpx.Response(
                200,
                json={"message": {"role": "assistant", "content": "See `app.py:1-5`."}},
            )
        return httpx.Response(404)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    ollama = OllamaClient(
        base_url="http://127.0.0.1:11434/",
        model="qwen2.5-coder:7b",
        http_client=http_client,
    )

    assert ollama.is_available() is True
    assert ollama.list_models() == ["llama3.2:latest", "qwen2.5-coder:7b"]
    assert ollama.is_model_available("llama3.2") is True
    assert ollama.is_model_available("qwen2.5-coder:7b") is True
    ollama.ensure_model_available()

    reply = ollama.generate("Where is app?", system_prompt="Be concise.")
    assert reply == "See `app.py:1-5`."
    assert captured_models == ["qwen2.5-coder:7b"]


def test_ollama_missing_model_shows_pull_instructions_and_available() -> None:
    """Missing models report `ollama pull <model>` and list installed models."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "mistral:latest"}]})
        if request.url.path == "/api/chat":
            return httpx.Response(404, json={"error": "model not found"}, request=request)
        return httpx.Response(404)

    client = OllamaClient(
        model="llama3",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    with pytest.raises(LLMError, match="ollama pull llama3") as exc_info:
        client.ensure_model_available()
    assert "mistral:latest" in str(exc_info.value)

    with pytest.raises(LLMError, match="ollama pull llama3") as chat_exc:
        client.generate("hello")
    assert "mistral:latest" in str(chat_exc.value)


def test_ollama_connection_refused_timeout_empty_and_invalid_responses() -> None:
    """OllamaClient handles connection refused, timeout, empty output, and invalid JSON."""

    def connect_error_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    offline_client = OllamaClient(
        http_client=httpx.Client(transport=httpx.MockTransport(connect_error_handler))
    )
    assert offline_client.is_available() is False
    with pytest.raises(LLMError, match="Cannot connect to Ollama"):
        offline_client.list_models()
    with pytest.raises(LLMError, match="Cannot connect to Ollama"):
        offline_client.generate("hello")

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out", request=request)

    timeout_client = OllamaClient(
        timeout=5.0,
        http_client=httpx.Client(transport=httpx.MockTransport(timeout_handler)),
    )
    with pytest.raises(LLMError, match="Timed out"):
        timeout_client.list_models()
    with pytest.raises(LLMError, match="timed out"):
        timeout_client.generate("hello")

    def empty_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"content": "   "}}, request=request)

    empty_client = OllamaClient(
        http_client=httpx.Client(transport=httpx.MockTransport(empty_handler))
    )
    with pytest.raises(LLMError, match="empty response"):
        empty_client.generate("hello")

    def invalid_json_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not-json", request=request)

    invalid_client = OllamaClient(
        http_client=httpx.Client(transport=httpx.MockTransport(invalid_json_handler))
    )
    with pytest.raises(LLMError, match="invalid JSON"):
        invalid_client.generate("hello")


def test_rag_pipeline_answer_question_and_empty_retrieval() -> None:
    """RAGPipeline synthesizes answers with context and handles empty retrieval safely."""

    class FakeLLM:
        def __init__(self) -> None:
            self.calls = 0
            self.last_prompt = ""

        def generate(self, prompt: str, system_prompt: str | None = None) -> str:
            self.calls += 1
            self.last_prompt = prompt
            return "Auth is handled in `auth.py:1-10`."

    pipeline = RAGPipeline(
        retriever=RepositoryRetriever(
            embedder=_FakeEmbedder(),
            vector_store=ChromaVectorStore(ephemeral=True),
        )
    )

    fake_llm = FakeLLM()
    empty_result = pipeline.answer_question("empty/repo", "How does auth work?", llm=fake_llm)
    assert empty_result.matches == []
    assert "No relevant context" in empty_result.answer
    assert fake_llm.calls == 0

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

    result = pipeline.answer_question("demo/repo", "How is auth handled?", llm=fake_llm, top_k=1)

    assert "auth.py:1-10" in result.answer
    assert "verify_token" in fake_llm.last_prompt
    assert len(result.matches) == 1

    class StreamingFakeLLM(FakeLLM):
        def stream_generate(self, prompt: str, system_prompt: str | None = None):
            yield "Auth "
            yield "uses `auth.py`."

    matches, stream = pipeline.stream_answer_question(
        "demo/repo",
        "How is auth handled?",
        llm=StreamingFakeLLM(),
        top_k=1,
    )
    assert len(matches) == 1
    assert list(stream) == ["Auth ", "uses `auth.py`."]


def test_ollama_stream_generate_progressive_and_done() -> None:
    """stream_generate yields tokens incrementally from NDJSON chunks until done."""
    captured_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        ndjson = (
            b'{"message": {"role": "assistant", "content": "See "}, "done": false}\n'
            b'{"message": {"role": "assistant", "content": "`app.py"}, "done": false}\n'
            b'{"message": {"role": "assistant", "content": ":1-5`."}, "done": false}\n'
            b'{"message": {"role": "assistant", "content": ""}, "done": true}\n'
        )
        return httpx.Response(200, content=ndjson, request=request)

    client = OllamaClient(
        model="llama3.2",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    tokens = list(client.stream_generate("Where is app?"))
    assert tokens == ["See ", "`app.py", ":1-5`."]
    assert captured_payloads[0]["stream"] is True


def test_ollama_stream_generate_error_cases() -> None:
    """stream_generate handles empty streams, malformed JSON, timeouts, and mid-stream drops."""

    def empty_stream_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=b'{"message": {"content": ""}, "done": true}\n',
            request=request,
        )

    empty_client = OllamaClient(
        http_client=httpx.Client(transport=httpx.MockTransport(empty_stream_handler))
    )
    with pytest.raises(LLMError, match="empty response"):
        list(empty_client.stream_generate("hello"))

    def malformed_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=b'{"message": {"content": "hi"}}\n{bad-json', request=request
        )

    malformed_client = OllamaClient(
        http_client=httpx.Client(transport=httpx.MockTransport(malformed_handler))
    )
    gen = malformed_client.stream_generate("hello")
    assert next(gen) == "hi"
    with pytest.raises(LLMError, match="malformed JSON"):
        next(gen)

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Stream timed out", request=request)

    timeout_client = OllamaClient(
        timeout=5.0,
        http_client=httpx.Client(transport=httpx.MockTransport(timeout_handler)),
    )
    with pytest.raises(LLMError, match="timed out"):
        list(timeout_client.stream_generate("hello"))

    class _DroppingStream(httpx.SyncByteStream):
        def __iter__(self):
            yield b'{"message": {"content": "Partial "}, "done": false}\n'
            raise httpx.RemoteProtocolError("peer closed connection")

    def dropping_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_DroppingStream(), request=request)

    dropping_client = OllamaClient(
        http_client=httpx.Client(transport=httpx.MockTransport(dropping_handler))
    )
    stream = dropping_client.stream_generate("hello")
    assert next(stream) == "Partial "
    with pytest.raises(LLMError, match="Connection interrupted"):
        next(stream)
