"""Centralised secret redaction, log filtering, and sensitive-file exclusion policy."""

from __future__ import annotations

import logging
import re
from pathlib import Path

# Secret redaction patterns
_GITHUB_TOKEN_RE = re.compile(r"\b(gh[pousr]_[A-Za-z0-9_]{10,}|github_pat_[A-Za-z0-9_]{10,})\b")
_BEARER_RE = re.compile(r"(?i)\b(Bearer|Token)\s+[A-Za-z0-9._\-+/=]{8,}")
_URL_CRED_RE = re.compile(r"(https?://)([^/\s:@]+(?::[^/\s:@]*)?)@")
_ENV_TOKEN_RE = re.compile(r"(?i)(OPENBAG_GITHUB_TOKEN\s*=\s*)([^\s\"']+)")
_GENERIC_KEY_RE = re.compile(r"\b(sk-[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z\-_]{20,})\b")

# Sensitive file exclusion policy
SAFE_EXAMPLE_FILENAMES = frozenset({".env.example", ".env.sample", ".env.template"})

SENSITIVE_DIR_NAMES = frozenset(
    {
        ".ssh",
        ".aws",
        ".gnupg",
        ".kube",
        ".docker",
        ".openbag",
        "chroma_db",
    }
)

SENSITIVE_FILENAMES = frozenset(
    {
        "credentials.json",
        "service-account.json",
        "secrets.json",
        "secrets.yaml",
        "secrets.yml",
        ".npmrc",
        ".pypirc",
        ".netrc",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "id_dsa",
        "known_hosts",
        "authorized_keys",
    }
)

SENSITIVE_EXTENSIONS = frozenset(
    {
        ".pem",
        ".key",
        ".p12",
        ".pfx",
        ".jks",
        ".keystore",
        ".kdbx",
        ".ovpn",
    }
)

_SENSITIVE_CONFIG_EXTENSIONS = frozenset(
    {".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".env", ".txt"}
)
_SENSITIVE_STEM_KEYWORDS = ("secret", "credential", "private_key")


def redact_secrets(text: str) -> str:
    """Redact common tokens, API keys, and embedded URL credentials from text."""
    if not text:
        return text
    sanitized = _GITHUB_TOKEN_RE.sub("[REDACTED_GITHUB_TOKEN]", text)
    sanitized = _BEARER_RE.sub(r"\1 [REDACTED]", sanitized)
    sanitized = _URL_CRED_RE.sub(r"\1[REDACTED]@", sanitized)
    sanitized = _ENV_TOKEN_RE.sub(r"\1[REDACTED]", sanitized)
    sanitized = _GENERIC_KEY_RE.sub("[REDACTED_KEY]", sanitized)
    return sanitized


class SanitizingLogFilter(logging.Filter):
    """Logging filter that redacts known secret patterns from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            formatted = record.getMessage()
            record.msg = redact_secrets(formatted)
            record.args = None
        except Exception:
            if isinstance(record.msg, str):
                record.msg = redact_secrets(record.msg)
            if record.args:
                if isinstance(record.args, tuple):
                    record.args = tuple(
                        redact_secrets(arg) if isinstance(arg, str) else arg for arg in record.args
                    )
                elif isinstance(record.args, dict):
                    record.args = {
                        k: redact_secrets(v) if isinstance(v, str) else v
                        for k, v in record.args.items()
                    }
        return True


def is_sensitive_file(path: str) -> tuple[bool, str | None]:
    """Return `(True, reason)` if `path` matches the sensitive-file exclusion policy."""
    file_path = Path(path)
    name_lower = file_path.name.lower()

    if name_lower in SAFE_EXAMPLE_FILENAMES:
        return False, None

    if any(part.lower() in SENSITIVE_DIR_NAMES for part in file_path.parts[:-1]):
        return True, "sensitive credential or storage directory"

    if name_lower == ".env" or name_lower.startswith(".env."):
        return True, "environment secret file"

    if name_lower in SENSITIVE_FILENAMES:
        return True, "credential or key file"

    suffix_lower = file_path.suffix.lower()
    if suffix_lower in SENSITIVE_EXTENSIONS:
        return True, "private key or certificate"

    stem_lower = file_path.stem.lower()
    if suffix_lower in _SENSITIVE_CONFIG_EXTENSIONS and any(
        kw in stem_lower for kw in _SENSITIVE_STEM_KEYWORDS
    ):
        return True, "secret-named configuration file"

    return False, None
