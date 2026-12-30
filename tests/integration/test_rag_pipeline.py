"""Integration tests for the combined RAG -> Ollama -> Citation -> History pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from openbag.llm import LLMError, OllamaClient
from openbag.rag import ConversationManager, RAGPipeline, RepositoryRetriever
from openbag.repository import chunk_repository, load_local_repository_files
from openbag.vectorstore import ChromaVectorStore

from .conftest import DeterministicEmbedder

pytestmark = pytest.mark.integration


def test_rag_end_to_end_citations_history_and_streaming(
    py_git_repo: Path,
    isolated_openbag_env: Path,
) -> None:
    """Tests Repo -> Chunk -> Chroma -> Retrieve -> Mocked Ollama -> Validated Answer & Stream."""
    loaded = load_local_repository_files(py_git_repo)
    chunks = chunk_repository(loaded)
    store = ChromaVectorStore(persist_dir=isolated_openbag_env / "chroma")
    pipeline = RAGPipeline(
        retriever=RepositoryRetriever(embedder=DeterministicEmbedder(), vector_store=store)
    )
    pipeline.index_repository("py/sample", chunks)

    captured_requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        captured_requests.append(payload)
        if payload.get("stream"):
            ndjson = (
                b'{"message": {"role": "assistant", "content": "See "}, "done": false}\n'
                b'{"message": {"role": "assistant", "content": "`src/auth.py:3-4`."}, '
                b'"done": false}\n'
                b'{"message": {"role": "assistant", "content": ""}, "done": true}\n'
            )
            return httpx.Response(200, content=ndjson, request=request)
        return httpx.Response(
            200,
            json={
                "message": {
                    "role": "assistant",
                    "content": "Token check is in `src/auth.py:3-4`, not `src/missing.py:99`.",
                }
            },
            request=request,
        )

    client = OllamaClient(
        model="llama3.2",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    conv = ConversationManager(max_pairs=3, max_chars=4000)

    # 1. Grounded non-streaming answer + citation validation
    ans = pipeline.answer_question(
        "py/sample",
        "How is auth token verified?",
        llm=client,
        conversation=conv,
    )
    assert "src/auth.py:3-4" in ans.answer
    assert "src/missing.py:99 [unverified]" in ans.answer
    assert [c.format_location() for c in ans.verified_citations] == ["src/auth.py:3-4"]
    assert [c.format_location() for c in ans.unsupported_citations] == ["src/missing.py:99"]
    assert len(conv) == 2

    # 2. Follow-up streaming answer uses conversation history
    matches, stream = pipeline.stream_answer_question(
        "py/sample",
        "Where is it called?",
        llm=client,
        conversation=conv,
    )
    assert matches
    tokens = list(stream)
    assert "".join(tokens) == "See `src/auth.py:3-4`."
    assert len(conv) == 4
    assert len(captured_requests[1]["messages"]) >= 4

    # 3. Interrupted stream does not save incomplete assistant response
    class _FailingStream(httpx.SyncByteStream):
        def __iter__(self):
            yield b'{"message": {"content": "Partial"}, "done": false}\n'
            raise httpx.RemoteProtocolError("drop")

    drop_client = OllamaClient(
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(200, stream=_FailingStream(), request=req)
            )
        )
    )
    _, broken = pipeline.stream_answer_question(
        "py/sample",
        "Another follow up",
        llm=drop_client,
        conversation=conv,
    )
    assert next(broken) == "Partial"
    with pytest.raises(LLMError, match="Connection interrupted"):
        next(broken)
    # Only the user message was added; incomplete assistant text was NOT saved
    assert len(conv) == 5
    assert conv.messages[-1].role == "user"
