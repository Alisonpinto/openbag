# OpenBag CLI Reference

## Commands

| Command | Description |
|---|---|
| `openbag version` / `--version` | Show the installed OpenBag version. |
| `openbag config` | Display active configuration with secrets masked. |
| `openbag setup` | Run the guided first-time setup wizard (`--check`, `--non-interactive`). |
| `openbag analyze <target>` | Inspect a local Git repo or GitHub URL, parse files, chunk code, and index into ChromaDB (`--no-index` to skip indexing; `analyse` is supported as an alias). |
| `openbag architecture [target]` | Generate directory tree, entry points, important modules, internal relationships, and Mermaid/Markdown architecture maps (`--depth`, `--format`, `--output`, `--max-nodes`, `--index/--no-index`). |
| `openbag technologies [target]` | Detect languages, frameworks, dependencies, package managers, and build tools without executing repository code. |
| `openbag onboard [target]` | Generate a contributor onboarding guide with key files, setup/test commands, and reading order (`--format`, `--output`, `--model`, `--ai/--no-ai`). |
| `openbag ask <question>` | Answer natural-language questions using RAG retrieval and Ollama (`--repo`, `--top-k`, `--model`, `--stream/--no-stream`). |
| `openbag explain-symbol <name>` | Explain a specific function or class (`--repo`, `--top-k`, `--model`). |
| `openbag issues` | Fetch and classify open GitHub issues (`--repo`, `--limit`, `--level`, `--model`). |
| `openbag explain-issue <number>` | Generate detailed, grounded issue guidance: explanation, relevant files, symbols, skills, implementation plan, and test suggestions (`--repo`, `--model`, `--format`, `--output`, `--ai/--no-ai`). |
| `openbag recommend` | Rank open GitHub issues matched to your developer profile (`--repo`, `--limit`, `--level`, `--min-score`, `--language`, `--experience`, `--model`). |
| `openbag start-contributing` | Run the end-to-end contribution discovery and interactive issue exploration workflow (`--limit`, `--level`, `--language`, `--experience`, `--repo`, `--model`, `--ai/--no-ai`, `--interactive/--non-interactive`). |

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
- `OPENBAG_MAX_HISTORY_PAIRS`: Maximum previous user/assistant turn pairs retained for follow-ups (`6`).
- `OPENBAG_MAX_HISTORY_CHARS`: Maximum total characters of conversation history sent per request (`6000`).
- `OPENBAG_DEV_LANGUAGES`: JSON list of languages (e.g. `["python"]`).
- `OPENBAG_DEV_EXPERIENCE`: `beginner`, `intermediate`, or `advanced`.
- `OPENBAG_DEV_KNOWLEDGE`: JSON list of knowledge areas (e.g. `["git", "linux"]`).

## Interactive Shell Commands

Running `openbag` with no arguments launches the interactive welcome interface with `Tab` autocomplete and `↑`/`↓` command history:

- **Tab Autocomplete**: Press `Tab` on an empty prompt or partial `/cmd` to see matching commands with descriptions; press `Tab` after `/model `, `/analyse `, `/architecture `, `/issues `, `/recommend `, or `/start-contributing ` for model, path, and option suggestions.
- **Command History**: Use `↑`/`↓` arrows to cycle through previous commands in the session (ignoring empty lines and consecutive duplicates) while preserving any partially typed draft. `/clear` clears conversation history without erasing command history.
- **Typo Suggestions**: Unknown slash commands (e.g. `/architecure`) display closest matching commands instead of running an unrelated action.
- **Shortcuts**: `Enter` submit · `Tab` autocomplete · `↑`/`↓` command history · `Ctrl+C` / `Ctrl+D` exit.

Supported inputs:

- `<question>`: Ask a natural-language question about the current indexed repository.
- `/model [name]`: Show installed Ollama models or switch the active model for the session.
- `/retry`: Retry the connection to the Ollama server and refresh model availability.
- `/clear`: Reset in-memory conversation history and redraw the welcome header (keeps the ChromaDB index and settings intact).
- `/analyse [target]`: Analyse and index a repository.
- `/architecture [target]`, `/technologies [target]`, `/onboard [target]`, `/issues`, `/explain-issue <n>`, `/recommend`, `/config`, `/clear`, `/help`, `/exit`.

## Ollama Setup & Troubleshooting

1. Install Ollama from [ollama.com](https://ollama.com/) and start it with `ollama serve`.
2. Pull your desired model manually (for example: `ollama pull llama3.2`).
3. Configure a custom host or default model via `OPENBAG_OLLAMA_BASE_URL` and `OPENBAG_OLLAMA_MODEL` in `.env`, or override per command with `--model <name>` / `/model <name>`.
4. If you see **Cannot connect to Ollama**, verify `ollama serve` is running and run `/retry`. If you see **Model not installed**, run `ollama pull <model>`.
5. **Streaming & Interruption**: Responses stream progressively in a live Markdown panel. Press `Ctrl+C` during generation to close the HTTP stream cleanly and keep the partial response; if the connection drops mid-stream, partial text is preserved alongside the error message.
6. **Conversation History**: Follow-up questions in the interactive shell automatically include bounded recent conversation history alongside freshly retrieved repository context. History stays strictly in memory, is sent only to your configured Ollama instance, and can be reset at any time with `/clear`.
7. **Grounded Answers & Citations**: OpenBag derives `path:start-end` file references directly from retrieved ChromaDB chunk metadata and validates citations in generated answers (flagging unverified references rather than guessing). When no sufficiently relevant context is retrieved, OpenBag reports insufficient evidence instead of calling the LLM; answers may still note uncertainty if retrieved snippets are partial.
8. **Technology Detection**: Supports Python (`requirements*.txt`, `pyproject.toml`, `Pipfile`, `setup.cfg`, static `setup.py`), Node.js (`package.json` + npm/Yarn/pnpm lockfiles), and Java (`pom.xml`, `build.gradle*`). Never executes repository code or installs dependencies; malformed or unsupported manifests produce warnings without blocking the rest of the summary.
9. **Architecture Mapping**: `openbag architecture` runs static analysis by default (Ollama is optional via `--index`) and supports `--depth`, `--format terminal|markdown|mermaid`, `--output`, and `--max-nodes`. Internal import relationship extraction supports Python (including relative imports, excluding stdlib/external packages) and relative JS/TS imports; unsupported languages are noted in the Limitations section.
10. **Contributor Onboarding**: `openbag onboard` reuses architecture and technology detection to recommend only files that actually exist in the repository, distinguishing `documented` commands (from README/CONTRIBUTING/`package.json`/`Makefile`) from `suggested` commands (inferred from manifests). Ollama is optional (`--ai`), and missing README, CONTRIBUTING, or test suites are reported under Limitations.
11. **Detailed Issue Guidance**: `openbag explain-issue <number>` combines `IssueClassifier`, RAG retrieval, and Tree-sitter/AST symbol extraction to produce beginner-friendly issue explanations, verified file/symbol references, required/helpful skills, implementation steps, and test suggestions. Works offline with `--no-ai` or when Ollama is unavailable.
12. **Start Contributing Workflow**: `openbag start-contributing` loads `DeveloperProfile`, discovers candidate repositories (explicit `--repo`, local Git remote, or public GitHub search), filters out PRs/closed/duplicate issues, ranks matches with `RecommendationEngine`, and lets you interactively explore `[d]etails`, `[f]iles`, `[p]lan`, and `[t]ests` via `IssueGuidanceGenerator`. Use `--non-interactive` for scripts/CI and `--no-ai` for offline heuristic mode.
13. **Personalised Recommendations**: `RecommendationEngine` evaluates skill overlap, experience compatibility, preferred language match, and estimated complexity, automatically excluding clearly unsuitable issues (unless explicitly filtered with `--level`) and explaining positive and negative scoring factors.
14. **Interactive Autocomplete**: Powered by `prompt_toolkit` (`OpenBagCompleter` and `CommandHistory`) for cross-platform `Tab` completion and `↑`/`↓` history on Linux and Windows terminals, falling back cleanly to standard input when stdin is not a TTY.
15. **Setup Wizard**: `openbag setup` stores user preferences and optional `OPENBAG_GITHUB_TOKEN` outside repositories in `~/.config/openbag/config.env` (`OPENBAG_CONFIG_FILE` overrides the path) using atomic writes and `0600` permissions on Unix. Existing `.env` and `OPENBAG_*` environment variables remain supported and take precedence.
16. **Testing**: See [docs/testing.md](testing.md) for unit, mocked integration (`pytest -m "integration and not live"`), and optional live Ollama/GitHub test markers.
