# OpenBag

**AI-powered CLI assistant for understanding open-source repositories and discovering contribution opportunities.**

OpenBag combines local-first Retrieval-Augmented Generation (RAG), Tree-sitter source-code parsing, ChromaDB vector search, GitHub API integration, and local LLM inference via Ollama to help developers explore unfamiliar codebases and find issues suited to their skills.

<div align="center">
<pre style="display:inline-block;text-align:center;background:#1e1e1e;color:#e5e7eb;padding:16px 24px;border-radius:8px;"> ██████╗ ██████╗ ███████╗███╗   ██╗<span style="color:#d97757;">██████╗  █████╗  ██████╗ </span>
██╔═══██╗██╔══██╗██╔════╝████╗  ██║<span style="color:#d97757;">██╔══██╗██╔══██╗██╔════╝ </span>
██║   ██║██████╔╝█████╗  ██╔██╗ ██║<span style="color:#d97757;">██████╔╝███████║██║  ███╗</span>
██║   ██║██╔═══╝ ██╔══╝  ██║╚██╗██║<span style="color:#d97757;">██╔══██╗██╔══██║██║   ██║</span>
╚██████╔╝██║     ███████╗██║ ╚████║<span style="color:#d97757;">██████╔╝██║  ██║╚██████╔╝</span>
 ╚═════╝ ╚═╝     ╚══════╝╚═╝  ╚═══╝<span style="color:#d97757;">╚═════╝ ╚═╝  ╚═╝ ╚═════╝ </span>

<b>Open<span style="color:#d97757;">Bag</span></b> <span style="color:#9ca3af;">v0.1.0  ·  Your Open-Source Contribution Companion</span>
<span style="color:#9ca3af;">Model:</span> qwen2.5-coder:3b <span style="color:#22c55e;">● connected</span>   <span style="color:#9ca3af;">Dir:</span> ~/Documents\openbag</pre>
</div>

## Prerequisites

- Python 3.10+
- Git
- [Ollama](https://ollama.com/) (for local LLM synthesis)

### Setting Up Ollama

1. **Install Ollama** (Linux):
   ```bash
   curl -fsSL https://ollama.com/install.sh | sh
   ```
2. **Start the Ollama server**:
   ```bash
   ollama serve
   ```
3. **Pull a model manually** (OpenBag never downloads models automatically):
   ```bash
   ollama pull llama3.2
   ```
4. **Verify the connection**:
   - Launch `openbag` and check the welcome banner (`● connected`) or run `/retry` inside the interactive shell.
   - Or run `openbag analyze .` followed by `openbag ask "Explain the project architecture"`.

### Troubleshooting Ollama

- **`Cannot connect to Ollama at http://localhost:11434`**: Ensure `ollama serve` is running, or set `OPENBAG_OLLAMA_BASE_URL` if using a custom host/port.
- **`Model '<name>' is not installed`**: Run `ollama pull <name>`, or switch models with `--model <name>` / `/model <name>`.
- **Request timeout**: Large models may take longer on CPU; try a smaller model such as `llama3.2` or `qwen2.5-coder:3b`.
- **Streaming & Interruption**: `openbag ask` and the interactive shell stream responses progressively as Ollama generates them (`--no-stream` disables streaming). Press `Ctrl+C` at any time to stop generation cleanly without losing partial output; if Ollama disconnects mid-stream, any text already generated is preserved above the error notice.
- **Conversation History & Privacy**: The interactive shell retains recent Q&A turns in memory (`OPENBAG_MAX_HISTORY_PAIRS=6`, `OPENBAG_MAX_HISTORY_CHARS=6000`) so follow-up questions like *"Where is it defined?"* reuse prior context while still retrieving fresh repository chunks. History is never written to disk or sent outside your local Ollama server, and `/clear` resets conversation history without touching the ChromaDB index or settings.
- **Grounded Answers & Citations**: OpenBag reranks retrieved chunks by semantic similarity, exact symbol/filename matches, and file diversity, formats explicit `path:start-end` citations from retrieved metadata, and flags any unverified citations (`[unverified]`). If the indexed repository lacks sufficient evidence for a question, OpenBag reports that clearly instead of guessing.
- **Technology & Dependency Detection**: `openbag technologies [target]` inspects Python (`requirements*.txt`, `pyproject.toml`, `Pipfile`, `setup.cfg`, static `setup.py` AST), Node.js (`package.json`, `package-lock.json`, `yarn.lock`, `pnpm-lock.yaml`), and Java (`pom.xml`, `build.gradle`, `build.gradle.kts`) files without executing repository code. Malformed or unsupported manifests (e.g. `Cargo.toml`, `go.mod`) are reported gracefully without interrupting detection.
- **Repository Architecture Maps**: `openbag architecture [target]` builds a static directory tree, detects entry points and important modules, maps internal Python and JS/TS import relationships, integrates Issue #5 technology detection, and exports terminal, Markdown, or Mermaid (`--format mermaid --output architecture.mmd`) reports without requiring Ollama or executing repository code.
- **Contributor Onboarding**: `openbag onboard [target]` generates a newcomer guide covering project overview, structure, key files, documented vs. suggested setup/run/test commands, prioritized reading order, and starter contribution steps (`--format terminal|markdown`, `--output ONBOARDING.md`, optional `--ai` with Ollama).
- **Detailed Issue Guidance**: `openbag explain-issue <number>` explains a GitHub issue in simple language, identifies verified relevant files and AST/Tree-sitter symbols, lists required vs. helpful skills, proposes a step-by-step implementation plan, and suggests tests grounded in existing test files (`--repo`, `--model`, `--format terminal|markdown`, `--output`, `--no-ai`).
- **Start Contributing Workflow**: `openbag start-contributing` orchestrates developer profile loading, repository discovery, open-issue filtering, suitability ranking, and interactive issue exploration (`--limit`, `--level`, `--language`, `--experience`, `--repo`, `--no-ai`, `--non-interactive`).
- **Personalised Issue Recommendations**: `openbag recommend` and `start-contributing` score issues across skill overlap, experience compatibility, preferred programming languages, and complexity, surfacing matched/unfamiliar skills, positive/negative factors, and filtering out clearly unsuitable issues.
- **Interactive Autocomplete & Command History**: In the `openbag` interactive shell, press `Tab` to autocomplete slash commands (`/analyse`, `/architecture`, `/start-contributing`, etc.) and arguments (local paths, installed Ollama models, CLI flags), use `↑`/`↓` arrows to navigate session command history while preserving your draft input, and get typo suggestions (`Did you mean /architecture?`) for unknown commands.
- **Interactive Setup Wizard**: `openbag setup` (or `/setup` in the interactive shell) checks Python, Git, dependencies, Ollama, embedding cache, and GitHub authentication, guides you through preferences safely without ever auto-downloading models, and saves configuration atomically to `~/.config/openbag/config.env` (`0600` permissions on Unix). Use `--check` or `--non-interactive` for read-only diagnostics.

### Example: Contribution Discovery Session

```text
$ openbag start-contributing --language python --level beginner --no-ai
╭────────────────────────── Developer Profile ──────────────────────────╮
│ Experience: beginner  |  Languages: Python  |  Knowledge: git, linux  │
╰───────────────────────────────────────────────────────────────────────╯
       OpenBag Contribution Discovery
┏━━━┳━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━┳━━━━━━━━━━━━━━━┓
┃ # ┃ Repository   ┃ Issue                ┃ Difficulty ┃ Score ┃ Matched       ┃
┡━━━╇━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━╇━━━━━━━━━━━━━━━┩
│ 1 │ owner/repo   │ #42 Improve CLI help │ Beginner   │   75% │ Python        │
└───┴──────────────┴──────────────────────┴────────────┴───────┴───────────────┘
Select an issue to explore (1-1, or 'q' to quit): 1
```

## Installation

### One-Command Install

**Linux / macOS:**

```bash
curl -fsSL https://raw.githubusercontent.com/Alisonpinto/openbag/main/install.sh | bash
```

**Windows (PowerShell):**

```powershell
irm https://raw.githubusercontent.com/Alisonpinto/openbag/main/install.ps1 | iex
```

**Direct `pipx` alternative:**

```bash
pipx install git+https://github.com/Alisonpinto/openbag.git
```

**Verify installation:**

```bash
openbag --help
openbag setup
```

> **Automated Environment Management:** The installer prefers `uv` (`uv tool install`) when available, then `pipx`, and otherwise creates an isolated virtual environment (`~/.local/share/openbag/venv` on Linux/macOS or `%LOCALAPPDATA%\openbag\venv` on Windows) without modifying system Python. To cleanly reset and reinstall, remove that environment (`uv tool uninstall openbag` or `rm -rf ~/.local/share/openbag/venv ~/.local/bin/openbag`) and re-run the installer.

### Manual / Development Install

```bash
git clone https://github.com/Alisonpinto/openbag.git
cd openbag
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Configuration

Run the interactive setup wizard (saves preferences safely outside repositories to `~/.config/openbag/config.env`):

```bash
openbag setup
openbag setup --check
```

Or copy `.env.example` to `.env` and adjust as needed:

```bash
cp .env.example .env
```

Key settings (all prefixed with `OPENBAG_`):
- `OPENBAG_OLLAMA_BASE_URL` (default: `http://localhost:11434`)
- `OPENBAG_OLLAMA_MODEL` (default: `llama3.2`)
- `OPENBAG_EMBEDDING_MODEL` (default: `BAAI/bge-small-en-v1.5`)
- `OPENBAG_VECTOR_DB_DIR` (default: `.openbag/chroma`)
- `OPENBAG_GITHUB_TOKEN` (optional; increases GitHub API rate limits)
- `OPENBAG_DEV_LANGUAGES`, `OPENBAG_DEV_EXPERIENCE`, `OPENBAG_DEV_KNOWLEDGE`

Inspect active settings at any time (secrets masked):

```bash
openbag config
```

## Usage

```bash
# Analyse and index a local repository or GitHub URL
openbag analyze .
openbag analyze https://github.com/owner/repository

# Generate repository architecture map, entry points, and Mermaid diagram
openbag architecture .
openbag architecture . --depth 3
openbag architecture . --format markdown --output architecture-report.md
openbag architecture . --format mermaid --output architecture.mmd

# Generate a contributor onboarding guide
openbag onboard .
openbag onboard . --format markdown --output ONBOARDING.md
openbag onboard https://github.com/owner/repository

# Detect languages, frameworks, dependencies, package managers, and build tools
openbag technologies .
openbag technologies https://github.com/owner/repository

# Ask questions about the indexed codebase
openbag ask "How is configuration loaded?"

# Explain a specific function or class
openbag explain-symbol OpenBagSettings

# List and classify open GitHub issues
openbag issues --level beginner

# Explain a specific GitHub issue with grounded implementation guidance
openbag explain-issue 42
openbag explain-issue 42 --repo owner/repo
openbag explain-issue 42 --format markdown --output issue-guide.md

# Run the end-to-end contribution discovery workflow
openbag start-contributing
openbag start-contributing --limit 10 --level beginner --language python
openbag start-contributing --repo owner/repo --no-ai

# Get personalised issue recommendations
openbag recommend --language python --experience beginner
```

See [docs/cli-reference.md](docs/cli-reference.md) for full command options.

## Development

```bash
# Run unit and mocked integration tests
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -m "not live" -v

# Run only mocked integration tests
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -m "integration and not live" -v

# Lint and format check
.venv/bin/ruff check .
.venv/bin/ruff format --check .
```

See [docs/testing.md](docs/testing.md) for live Ollama/GitHub test instructions and [docs/security-and-privacy.md](docs/security-and-privacy.md) for security, credential handling, and local data privacy details.

## Live Demo & Proof

Environment diagnostics (`openbag setup --check`) and the interactive OpenBag CLI launch screen running locally with Ollama:

<div align="center">
  <img src="screenshot/proof.png" alt="OpenBag Environment Check and CLI Banner" width="820" />
  <br /><br />
  <img src="screenshot/proof1.png" alt="OpenBag Guided Setup and Model Selection" width="820" />
  <br /><br />
  <img src="screenshot/proof2.png" alt="OpenBag Setup Summary and Next Commands" width="820" />
</div>

## License

MIT License — see [LICENSE](LICENSE).
