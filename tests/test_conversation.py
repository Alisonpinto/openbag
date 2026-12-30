"""Tests for ConversationManager, multi-turn RAG history, and streaming history safety."""

from __future__ import annotations

import json

import httpx
import pytest

from openbag.llm import LLMError, OllamaClient
from openbag.rag import ConversationManager, RAGPipeline, RepositoryRetriever
from openbag.repository import CodeChunk
from openbag.vectorstore import ChromaVectorStore


class _FakeEmbedder:
    """Minimal deterministic embedder for multi-turn RAG tests."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        lowered = query.lower()
        return [float("verify_token" in lowered or "auth" in lowered), 0.1]


def test_conversation_manager_order_limits_and_clear() -> None:
    """ConversationManager maintains order, ignores blanks, enforces limits, and clears."""
    cm = ConversationManager(max_pairs=2, max_chars=50, max_message_chars=30)

    cm.add_user_message("   ")
    cm.add_assistant_message("")
    assert len(cm) == 0

    cm.add_user_message("First question")
    cm.add_assistant_message("First answer")
    cm.add_user_message("Second question")
    cm.add_assistant_message("Second answer")
    cm.add_user_message("Third question")
    cm.add_assistant_message("Third answer")

    # Retained messages trimmed to max_pairs=2 (4 messages)
    assert len(cm) == 4
    assert [m.content for m in cm.messages] == [
        "Second question",
        "Second answer",
        "Third question",
        "Third answer",
    ]

    # Char limit trims oldest messages while preserving chronological order
    bounded = cm.get_history(max_chars=26)
    assert bounded == [
        {"role": "user", "content": "Third question"},
        {"role": "assistant", "content": "Third answer"},
    ]

    cm.clear()
    assert len(cm) == 0
    assert cm.get_history() == []


def test_rag_followup_includes_history_and_repo_context() -> None:
    """Follow-up questions send prior conversation turns alongside fresh RAG context."""
    captured_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(payload)
        turn = len(captured_payloads)
        return httpx.Response(
            200,
            json={
                "message": {
                    "role": "assistant",
                    "content": f"Answer {turn} citing `auth.py:1-5`.",
                }
            },
            request=request,
        )

    client = OllamaClient(
        model="llama3.2",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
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
                chunk_id="auth.py:1-5:0",
                file_path="auth.py",
                language="python",
                content="def verify_token(tok): return bool(tok)",
                start_line=1,
                end_line=5,
                symbol_name="verify_token",
                symbol_kind="function",
            )
        ],
    )

    conv = ConversationManager(max_pairs=2, max_chars=2000)

    first = pipeline.answer_question(
        "demo/repo", "How does auth work?", llm=client, conversation=conv
    )
    assert "Answer 1" in first.answer
    assert len(conv) == 2

    second = pipeline.answer_question(
        "demo/repo", "Where is it defined?", llm=client, conversation=conv
    )
    assert "Answer 2" in second.answer
    assert len(conv) == 4

    second_messages = captured_payloads[1]["messages"]
    roles = [m["role"] for m in second_messages]
    assert roles == ["system", "user", "assistant", "user"]
    assert second_messages[1]["content"] == "How does auth work?"
    assert "Answer 1" in second_messages[2]["content"]
    assert "verify_token" in second_messages[3]["content"]
    assert "Where is it defined?" in second_messages[3]["content"]


def test_streaming_and_failed_requests_preserve_history_integrity() -> None:
    """Completed streams save assistant turns; interrupted or failed requests do not."""

    class _MixedStreamLLM:
        def __init__(self, fail_midstream: bool = False) -> None:
            self.fail_midstream = fail_midstream

        def generate(self, prompt: str, system_prompt: str | None = None, history=None) -> str:
            raise LLMError("Ollama offline")

        def stream_generate(self, prompt: str, system_prompt: str | None = None, history=None):
            yield "Part 1 "
            if self.fail_midstream:
                raise LLMError("Connection dropped")
            yield "Part 2"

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
                chunk_id="auth.py:1-5:0",
                file_path="auth.py",
                language="python",
                content="def verify_token(): return True",
                start_line=1,
                end_line=5,
            )
        ],
    )

    conv = ConversationManager()

    # Non-streaming failure should not corrupt history
    with pytest.raises(LLMError):
        pipeline.answer_question(
            "demo/repo", "Auth question", llm=_MixedStreamLLM(), conversation=conv
        )
    assert len(conv) == 0

    # Completed stream records both user and assistant messages
    _, ok_stream = pipeline.stream_answer_question(
        "demo/repo", "Explain auth", llm=_MixedStreamLLM(fail_midstream=False), conversation=conv
    )
    assert list(ok_stream) == ["Part 1 ", "Part 2"]
    assert [m.role for m in conv.messages] == ["user", "assistant"]
    assert conv.messages[1].content == "Part 1 Part 2"

    # Interrupted stream records user message, NOT incomplete assistant message
    _, broken_stream = pipeline.stream_answer_question(
        "demo/repo",
        "Follow up",
        llm=_MixedStreamLLM(fail_midstream=True),
        conversation=conv,
    )
    assert next(broken_stream) == "Part 1 "
    with pytest.raises(LLMError, match="Connection dropped"):
        next(broken_stream)
    assert [m.role for m in conv.messages] == ["user", "assistant", "user"]
