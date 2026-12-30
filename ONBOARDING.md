# Contributor Onboarding Guide: Alisonpinto/openbag

## 1. Project Overview

`Alisonpinto/openbag` is a project using python, markdown, text, toml (Pydantic). From README: **AI-powered CLI assistant for understanding open-source repositories and discovering contribution opportunities.**

## 2. Project Structure

The repository organizes files across top-level directories: docs, openbag, screenshot, tests. Detected entry point(s): openbag -> openbag.main:app, openbag/main.py. Package managers: pip.

```text
.
├── docs/
│   └── cli-reference.md
├── openbag/
│   ├── cli/
│   │   ├── __init__.py
│   │   ├── commands.py
│   │   ├── interactive.py
│   │   └── streaming.py
│   ├── embeddings/
│   │   ├── __init__.py
│   │   └── generator.py
│   ├── github/
│   │   ├── __init__.py
│   │   ├── client.py
│   │   ├── issues.py
│   │   └── repositories.py
│   ├── intelligence/
│   │   ├── __init__.py
│   │   ├── architecture_mapper.py
│   │   ├── issue_classifier.py
│   │   ├── repository_analyzer.py
│   │   └── technology_detector.py
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── ollama.py
│   │   └── prompts.py
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── citations.py
│   │   ├── conversation.py
│   │   ├── pipeline.py
│   │   └── retriever.py
│   ├── recommendations/
│   │   ├── __init__.py
│   │   └── engine.py
│   ├── repository/
│   │   ├── __init__.py
│   │   ├── chunker.py
│   │   ├── loader.py
│   │   └── parser.py
│   ├── vectorstore/
│   │   ├── __init__.py
│   │   └── chroma.py
│   ├── __init__.py
│   ├── config.py
│   └── main.py
├── screenshot/
│   └── image.png
├── tests/
│   ├── test_architecture_mapper.py
│   ├── test_citations_and_retrieval.py
│   ├── test_cli.py
│   ├── test_config.py
│   ├── test_conversation.py
│   ├── test_github.py
│   ├── test_intelligence.py
│   ├── test_interactive.py
│   ├── test_llm.py
│   ├── test_rag.py
│   ├── test_recommendations.py
│   ├── test_repository.py
│   └── test_technology_detector.py
├── .env.example
├── .gitignore
├── architecture-report.md
├── architecture.mmd
├── LICENSE
├── pyproject.toml
├── README.md
└── THE_PLAN.md
```

## 3. Important Files

| Priority | File | Purpose | Why It Matters |
|---|---|---|---|
| P1 | `README.md` | Project documentation | Explains project goals and basic usage. |
| P2 | `LICENSE` | License | Defines legal terms for using and contributing code. |
| P2 | `openbag/main.py` | Application entry point | Conventional Python startup filename 'main.py' |
| P2 | `pyproject.toml` | Dependency / build manifest | Declares project dependencies, scripts, and tooling. |
| P3 | `openbag/cli/__init__.py` | Cli module | CLI command or terminal interface module |
| P3 | `openbag/cli/commands.py` | Cli module | CLI command or terminal interface module |
| P3 | `openbag/cli/interactive.py` | Cli module | CLI command or terminal interface module |
| P3 | `openbag/cli/streaming.py` | Cli module | CLI command or terminal interface module |
| P3 | `openbag/config.py` | Configuration module | Application configuration and settings |
| P3 | `openbag/intelligence/__init__.py` | Service module | Core domain or AI processing pipeline |
| P3 | `openbag/intelligence/architecture_mapper.py` | Cli module | CLI command or terminal interface module |
| P3 | `openbag/intelligence/issue_classifier.py` | Service module | Core domain or AI processing pipeline |
| P3 | `openbag/intelligence/repository_analyzer.py` | Service module | Core domain or AI processing pipeline |
| P3 | `openbag/intelligence/technology_detector.py` | Service module | Core domain or AI processing pipeline |
| P3 | `openbag/llm/__init__.py` | Service module | Core domain or AI processing pipeline |

## 4. How to Install and Run

- **Run** (`documented`, from `README.md`): `git clone https://github.com/Alisonpinto/openbag.git`
- **Run** (`documented`, from `README.md`): `cd openbag`
- **Install** (`documented`, from `README.md`): `pip install -e ".[dev]"`
- **Configure** (`documented`, from `README.md`): `cp .env.example .env`
- **Run** (`documented`, from `README.md`): `openbag config`
- **Run** (`documented`, from `README.md`): `openbag analyse .`
- **Run** (`documented`, from `README.md`): `openbag analyse https://github.com/owner/repository`
- **Run** (`documented`, from `README.md`): `openbag architecture .`
- **Run** (`documented`, from `README.md`): `openbag architecture . --depth 3`
- **Run** (`documented`, from `README.md`): `openbag architecture . --format markdown --output architecture-report.md`

## 5. How to Run Tests

- **pytest** (`documented`, from `README.md`): `pytest -v`

## 6. Recommended Reading Order

1. `README.md` — Project documentation: Explains project goals and basic usage.
2. `LICENSE` — License: Defines legal terms for using and contributing code.
3. `openbag/main.py` — Application entry point: Conventional Python startup filename 'main.py'
4. `pyproject.toml` — Dependency / build manifest: Declares project dependencies, scripts, and tooling.
5. `openbag/cli/__init__.py` — Cli module: CLI command or terminal interface module
6. `openbag/cli/commands.py` — Cli module: CLI command or terminal interface module
7. `openbag/cli/interactive.py` — Cli module: CLI command or terminal interface module
8. `openbag/cli/streaming.py` — Cli module: CLI command or terminal interface module

## 7. Suggested First Contribution Steps

- Start by reading `README.md`, `LICENSE`, `openbag/main.py` to understand project goals and setup.
- Run the test suite (`pytest -v`) to verify your local setup.
- Run `openbag issues --level beginner` or `openbag recommend` to find starter issues.

## 8. Warnings & Analysis Limitations

- Mermaid diagram capped at 25 nodes for readability.
- No CONTRIBUTING guide was found.
