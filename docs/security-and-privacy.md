# Security and Privacy in OpenBag

OpenBag is designed as a **local-first** CLI assistant. This document explains what data OpenBag processes, where it is stored, what leaves your machine, and the current security boundaries.

## 1. Local Processing vs. External Services

- **Repository Processing & Indexing**: File loading, Tree-sitter parsing, chunking, technology detection, architecture mapping, and onboarding run locally on your machine.
- **ChromaDB Vector Store**: Embeddings and chunk metadata are stored locally on disk (default: `.openbag/chroma` or `OPENBAG_VECTOR_DB_DIR`) with `0700` directory permissions on Unix-like systems.
  - **Note**: Local embeddings and metadata are **not encrypted at rest** and contain snippets derived from the indexed repository.
- **Ollama (Local LLM)**: When `OPENBAG_OLLAMA_BASE_URL` points to `http://localhost:11434`, retrieved code context and conversation history stay on your machine. If you configure a remote Ollama host, prompts are sent to that configured endpoint.
- **GitHub API**: Only when analysing a remote GitHub URL, fetching issues, or searching repositories does OpenBag contact `api.github.com` (sending your optional `OPENBAG_GITHUB_TOKEN` in the `Authorization` header, never in URLs or logs).

## 2. Credential Storage & Redaction

- **Token Storage**: `openbag setup` stores `OPENBAG_GITHUB_TOKEN` outside repositories in `~/.config/openbag/config.env` (`OPENBAG_CONFIG_FILE` overrides this path) with `0600` permissions on Unix-like systems.
- **Secret Redaction**: `openbag/security.py` (`redact_secrets` and `SanitizingLogFilter`) redacts common GitHub tokens (`ghp_...`, `github_pat_...`), Bearer tokens, embedded URL credentials, and common API key prefixes from error messages and logs.
- **`.gitignore` Protections**: `.env`, `.env.*` (except `.env.example` / `.env.sample`), private keys (`*.pem`, `*.key`), credential files (`credentials.json`, `secrets.json`), `.openbag/`, and `chroma_db/` are excluded from Git.

## 3. Sensitive-File Exclusion Policy

Before reading, embedding, or indexing, `is_sensitive_file()` excludes:
- `.env` and `.env.*` (while keeping safe templates like `.env.example`)
- Private keys and certificates (`*.pem`, `*.key`, `*.p12`, `*.pfx`, `*.jks`, `*.keystore`)
- Credential directories (`.ssh/`, `.aws/`, `.gnupg/`, `.kube/`, `.docker/`, `.openbag/`, `chroma_db/`)
- Credential files (`credentials.json`, `service-account.json`, `secrets.json`, `secrets.yaml`, `.npmrc`, `.pypirc`, `.netrc`, `id_rsa`, `id_ed25519`, etc.)
- Configuration files (`*.json`, `*.yaml`, `*.toml`, `*.ini`, `*.cfg`, `*.txt`) whose filename contains `secret`, `credential`, or `private_key`

## 4. Inspecting and Deleting Local Indexed Data

- View active configuration (secrets masked): `openbag config`
- Delete local repository embeddings: `rm -rf .openbag/chroma` (or the path in `OPENBAG_VECTOR_DB_DIR`)
- Delete saved user preferences/token: `rm -f ~/.config/openbag/config.env`

## 5. Known Limitations

- Pattern-based secret redaction and filename-based exclusions cannot detect every possible secret format or custom credential filename. Always review repositories before indexing or sharing generated Markdown reports.
- Local ChromaDB storage relies on OS filesystem permissions (`0700`) rather than application-level database encryption.
