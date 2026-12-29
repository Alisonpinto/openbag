# OpenBag CLI Reference

## Commands

| Command | Description |
|---|---|
| `openbag version` / `--version` | Show the installed OpenBag version. |
| `openbag config` | Display active configuration with secrets masked. |
| `openbag analyse <target>` | Inspect a local Git repo or GitHub URL, parse files, chunk code, and index into ChromaDB (`--no-index` to skip indexing). |
| `openbag architecture [target]` | Summarize repository structure, directories, languages, key symbols, and architecture overview. |
| `openbag ask <question>` | Answer natural-language questions using RAG retrieval and Ollama (`--repo`, `--top-k`, `--model`). |
| `openbag explain-symbol <name>` | Explain a specific function or class (`--repo`, `--top-k`, `--model`). |
| `openbag issues` | Fetch and classify open GitHub issues (`--repo`, `--limit`, `--level`, `--model`). |
| `openbag explain-issue <number>` | Show difficulty classification, required skills, relevant files, and starting point for an issue (`--repo`, `--model`). |
| `openbag recommend` | Rank open GitHub issues matched to your developer profile (`--repo`, `--limit`, `--level`, `--min-score`, `--language`, `--experience`, `--model`). |

## Environment Variables

All environment variables use the `OPENBAG_` prefix and can be placed in `.env`:

- `OPENBAG_LLM_PROVIDER`: LLM backend (`ollama`).
- `OPENBAG_OLLAMA_BASE_URL`: Ollama server URL (`http://localhost:11434`).
- `OPENBAG_OLLAMA_MODEL`: Ollama model name (`llama3.2`).
- `OPENBAG_EMBEDDING_MODEL`: SentenceTransformers model (`BAAI/bge-small-en-v1.5`).
- `OPENBAG_VECTOR_DB_DIR`: ChromaDB persistence path (`.openbag/chroma`).
- `OPENBAG_GITHUB_TOKEN`: Optional GitHub personal access token.
- `OPENBAG_MAX_FILE_SIZE_KB`: Maximum source file size to index (`512`).
- `OPENBAG_RETRIEVAL_TOP_K`: Default number of retrieved chunks (`5`).
- `OPENBAG_DEV_LANGUAGES`: JSON list of languages (e.g. `["python"]`).
- `OPENBAG_DEV_EXPERIENCE`: `beginner`, `intermediate`, or `advanced`.
- `OPENBAG_DEV_KNOWLEDGE`: JSON list of knowledge areas (e.g. `["git", "linux"]`).
