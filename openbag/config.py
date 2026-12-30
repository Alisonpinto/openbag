"""Configuration management for OpenBag."""

from __future__ import annotations

import os
import tempfile
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import (
    BaseSettings,
    DotEnvSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)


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


def get_user_config_path() -> Path:
    """Return the user-level OpenBag config file path outside repository directories."""
    override = os.environ.get("OPENBAG_CONFIG_FILE")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".config" / "openbag" / "config.env"


def is_setup_completed(config_path: Path | None = None) -> bool:
    """Return True when the user-level OpenBag configuration file exists."""
    target = config_path or get_user_config_path()
    return target.is_file()


def save_user_config(updates: dict[str, str], config_path: Path | None = None) -> Path:
    """Atomically merge `updates` into the user config file with restricted permissions."""
    target = config_path or get_user_config_path()
    target.parent.mkdir(parents=True, exist_ok=True)

    existing: dict[str, str] = {}
    if target.is_file():
        for raw_line in target.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            existing[key.strip()] = val.strip()

    for key, val in updates.items():
        existing[key] = val

    lines = ["# OpenBag user configuration (managed by `openbag setup`)"]
    for key, val in existing.items():
        lines.append(f"{key}={val}")
    payload = "\n".join(lines) + "\n"

    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".config.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        if os.name == "posix":
            os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


class OpenBagSettings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_prefix="OPENBAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        user_dotenv = DotEnvSettingsSource(
            settings_cls,
            env_file=get_user_config_path(),
            env_file_encoding="utf-8",
        )
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            user_dotenv,
            file_secret_settings,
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
