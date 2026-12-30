"""Prompt templates for OpenBag LLM interactions."""

from __future__ import annotations

CODEBASE_QA_SYSTEM_PROMPT = (
    "You are OpenBag, an AI assistant helping developers understand open-source repositories.\n"
    "Follow these rules strictly:\n"
    "1. Treat the retrieved repository context as your primary source of truth.\n"
    "2. Do NOT invent functions, classes, files, dependencies, or implementation details.\n"
    "3. Never pretend to have inspected files that are not in the retrieved context.\n"
    "4. Always cite exact file paths and line ranges shown in the context "
    "(e.g., `src/auth.py:42-68`).\n"
    "5. Clearly distinguish confirmed facts from reasonable inferences.\n"
    "6. If the retrieved evidence is incomplete or does not contain the answer, "
    "explicitly state what is missing."
)


def build_codebase_qa_prompt(
    question: str,
    context: str,
    repo_name: str,
) -> tuple[str, str]:
    """Build `(system_prompt, user_prompt)` for repository Q&A."""
    user_prompt = (
        f"Repository: {repo_name}\n\n"
        f"Retrieved Repository Context (source of truth):\n{context}\n\n"
        f"Developer Question: {question}\n\n"
        "Answer accurately using only the retrieved context above, citing exact file paths "
        "and line ranges."
    )
    return CODEBASE_QA_SYSTEM_PROMPT, user_prompt
