"""LLM integration for OpenBag."""

from openbag.llm.ollama import LLMError, LLMProvider, OllamaClient
from openbag.llm.prompts import CODEBASE_QA_SYSTEM_PROMPT, build_codebase_qa_prompt

__all__ = [
    "CODEBASE_QA_SYSTEM_PROMPT",
    "LLMError",
    "LLMProvider",
    "OllamaClient",
    "build_codebase_qa_prompt",
]
