"""Prompt templates for OpenBag LLM interactions."""

from __future__ import annotations

CODEBASE_QA_SYSTEM_PROMPT = (
    "You are OpenBag, an AI assistant helping developers understand open-source repositories. "
    "Answer questions concisely using ONLY the provided repository context. "
    "Always cite relevant file paths and line ranges (e.g., `path/to/file.py:10-25`). "
    "Do not invent files, symbols, or behaviour not shown in the context. "
    "If the provided context does not contain enough information to answer, say so clearly."
)


def build_codebase_qa_prompt(
    question: str,
    context: str,
    repo_name: str,
) -> tuple[str, str]:
    """Build `(system_prompt, user_prompt)` for repository Q&A."""
    user_prompt = (
        f"Repository: {repo_name}\n\n"
        f"Retrieved Context:\n{context}\n\n"
        f"Developer Question: {question}\n\n"
        "Provide a clear, accurate explanation referencing the relevant files and line numbers."
    )
    return CODEBASE_QA_SYSTEM_PROMPT, user_prompt
