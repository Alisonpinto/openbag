"""Configuration management for OpenBag."""

from __future__ import annotations

from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class DifficultyLevel(str, Enum):
    """Estimated difficulty level for GitHub issues and developer profiles."""

    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"


class DeveloperProfile(BaseModel):
    """Developer skill profile used for personalised issue recommendations."""

    languages: list[str] = Field(default_factory=list)
    experience: DifficultyLevel = DifficultyLevel.BEGINNER
    knowledge: list[str] = Field(default_factory=list)


class OpenBagSettings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_prefix="OPENBAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM settings
    llm_provider: str = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"

    # Embeddings & vector store
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    vector_db_dir: Path = Path(".openbag/chroma")

    # GitHub API
    github_token: SecretStr | None = None

    # Indexing & retrieval
    max_file_size_kb: int = Field(default=512, ge=1)
    retrieval_top_k: int = Field(default=5, ge=1)

    # Conversation history limits
    max_history_pairs: int = Field(default=6, ge=0)
    max_history_chars: int = Field(default=6000, ge=0)

    # Developer profile
    dev_languages: list[str] = Field(default_factory=list)
    dev_experience: DifficultyLevel = DifficultyLevel.BEGINNER
    dev_knowledge: list[str] = Field(default_factory=list)

    @property
    def developer_profile(self) -> DeveloperProfile:
        """Build a structured developer profile from configured settings."""
        return DeveloperProfile(
            languages=self.dev_languages,
            experience=self.dev_experience,
            knowledge=self.dev_knowledge,
        )

    def masked_summary(self) -> dict[str, str]:
        """Return display-safe key/value pairs with sensitive credentials masked."""
        has_token = self.github_token is not None and bool(self.github_token.get_secret_value())
        token_display = "*** (configured)" if has_token else "Not set"

        return {
            "llm_provider": self.llm_provider,
            "ollama_base_url": self.ollama_base_url,
            "ollama_model": self.ollama_model,
            "embedding_model": self.embedding_model,
            "vector_db_dir": str(self.vector_db_dir),
            "github_token": token_display,
            "max_file_size_kb": str(self.max_file_size_kb),
            "retrieval_top_k": str(self.retrieval_top_k),
            "dev_languages": ", ".join(self.dev_languages) or "None",
            "dev_experience": self.dev_experience.value,
            "dev_knowledge": ", ".join(self.dev_knowledge) or "None",
        }


def get_settings() -> OpenBagSettings:
    """Load and validate OpenBag settings."""
    return OpenBagSettings()
