# 🎒 OpenBag

### Your AI-powered companion for open-source development.

OpenBag is an open-source, AI-powered command-line assistant designed to help developers understand unfamiliar GitHub repositories, explore their codebases, analyse open issues and discover contribution opportunities based on their technical skills.

The goal is simple: make contributing to open-source projects easier, especially for developers who want to start contributing but struggle to understand large codebases or find issues suitable for their experience level.

Instead of manually exploring hundreds of files and GitHub issues, OpenBag uses Retrieval-Augmented Generation (RAG), Large Language Models (LLMs) and repository analysis to help developers understand projects directly from their terminal.

**Project Status:** 🚧 Under Development

**Project Type:** CLI / Artificial Intelligence / RAG / Developer Tools

**Primary Language:** Python

**Target Platform:** Linux (initially)

---

## 📌 Table of Contents

- [What is OpenBag?](#-what-is-openbag)
- [The Problem](#-the-problem)
- [Project Objectives](#-project-objectives)
- [Core Features](#-core-features)
- [How OpenBag Works](#-how-openbag-works)
- [System Architecture](#-system-architecture)
- [Technology Stack](#-technology-stack)
- [RAG Pipeline](#-rag-pipeline)
- [Issue Classification](#-issue-classification)
- [Project Structure](#-project-structure)
- [Development Roadmap](#-development-roadmap)
- [Installation](#-installation)
- [Usage](#-usage)
- [Configuration](#-configuration)
- [Future Improvements](#-future-improvements)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🤔 What is OpenBag?

OpenBag is a local-first AI assistant that helps developers explore and understand open-source repositories.

A developer can provide a GitHub repository URL or run OpenBag inside an already cloned repository.

OpenBag will analyse the repository, process its files, build a searchable knowledge base and use an LLM to answer questions about the codebase.

It will also retrieve open GitHub issues, analyse their descriptions and requirements, and classify them according to their estimated difficulty.

Eventually, OpenBag will recommend issues based on the developer's skills and experience.

The entire experience will be accessible through a command-line interface.

### Example

Imagine you want to contribute to an unfamiliar Python project.

You clone the repository and run:

```bash
openbag analyse .
```

OpenBag analyses the repository and prepares its knowledge base.

You can then ask:

```bash
openbag ask "How is authentication implemented?"
```

Or:

```bash
openbag issues --level beginner
```

OpenBag will help you understand the project and discover potential contribution opportunities without leaving your terminal.

---

## 🚧 The Problem

Contributing to open-source projects can be difficult, particularly for beginners.

Some common challenges include:

1. Understanding an unfamiliar repository and its architecture.
2. Finding where specific functionality is implemented.
3. Understanding how different modules interact.
4. Identifying beginner-friendly GitHub issues.
5. Determining the technical skills required to solve an issue.
6. Understanding which files might need modifications.
7. Knowing where to start when attempting an issue.

OpenBag aims to address these challenges through repository-aware AI assistance.

---

## 🎯 Project Objectives

The primary objectives of OpenBag are:

- Build an AI assistant specifically for open-source development.
- Understand GitHub repositories using RAG.
- Enable natural-language conversations with codebases.
- Integrate local LLM inference using Ollama.
- Retrieve and analyse GitHub issues.
- Estimate issue difficulty based on technical complexity.
- Recommend issues based on developer skill profiles.
- Provide useful explanations and implementation guidance.
- Keep the application accessible through the Linux terminal.

---

## ✨ Core Features

The following features are planned for OpenBag.

### 1. GitHub Repository Integration

Allow developers to provide a public GitHub repository URL.

OpenBag will:

- Fetch repository metadata.
- Retrieve repository files.
- Read README and documentation.
- Identify supported programming languages.
- Retrieve repository structure.
- Fetch open GitHub issues.

It should also support analysing an existing local Git repository.

### 2. Repository Understanding

OpenBag will analyse the repository and help developers understand its structure.

Potential capabilities:

- Explain repository architecture.
- Identify important modules and directories.
- Understand relationships between source files.
- Identify important functions and classes.
- Explain how specific functionality works.
- Identify dependencies and configuration files.

### 3. RAG-Powered Codebase Chat

OpenBag will implement a Retrieval-Augmented Generation pipeline.

Developers will be able to ask questions about the repository in natural language.

Examples:

```bash
openbag ask "Explain the project architecture"

openbag ask "Where is the database connection handled?"

openbag ask "How does the application process user requests?"

openbag ask "Which files handle authentication?"
```

The system will retrieve relevant repository context and pass it to the configured LLM.

Responses should include references to relevant files and, where possible, line numbers.

### 4. GitHub Issue Analysis

OpenBag will retrieve open issues from GitHub repositories.

It will analyse:

- Issue descriptions.
- Labels.
- Comments and discussions, where available.
- Related files and modules.
- Technical requirements.
- Potential implementation complexity.

### 5. Issue Difficulty Classification

One of OpenBag's main features will be classifying issues according to estimated difficulty.

Initial classification:

| Level | Description |
|---|---|
| Beginner | Small, isolated changes with limited technical complexity. |
| Intermediate | Requires understanding multiple modules or existing functionality. |
| Advanced | Requires deeper architectural knowledge or significant changes. |

Classification will consider:

- Existing GitHub labels.
- Issue descriptions.
- Number of potentially affected files.
- Dependencies between modules.
- Required technical knowledge.
- Estimated implementation complexity.

These classifications are estimates, not guaranteed difficulty ratings.

### 6. Personalised Issue Recommendations

OpenBag will eventually maintain a developer skill profile.

For example:

```text
Developer Profile

Programming Languages:
- Python
- Bash

Experience:
- Beginner

Knowledge:
- Linux
- Git
- Basic APIs
```

Based on this information, OpenBag will recommend potentially suitable issues.

Recommendations should include:

- Issue title and GitHub link.
- Estimated difficulty.
- Required skills.
- Relevant repository files.
- Why the issue is suitable.
- Suggested starting points.
- Possible implementation approach.

---

# 🏗️ How OpenBag Works

The following diagram illustrates the intended workflow.

```mermaid
flowchart TD
    A["Developer"] --> B["OpenBag CLI"]
    B --> C["Repository Input"]
    C --> D["GitHub API / Local Git Repository"]
    D --> E["Repository Ingestion"]
    E --> F["File Filtering & Parsing"]
    F --> G["Code Chunking"]
    G --> H["Embedding Generation"]
    H --> I["ChromaDB Vector Database"]

    I --> J["RAG Retrieval Engine"]
    J --> K["Ollama / LLM"]
    K --> L["Repository-aware Responses"]

    D --> M["GitHub Issues"]
    M --> N["Issue Analysis"]
    N --> O["Difficulty Classification"]
    O --> P["Personalised Recommendations"]

    L --> Q["Terminal Output"]
    P --> Q
```

---

# 🧠 System Architecture

OpenBag will follow a modular architecture.

Each component will have a separate responsibility.

```text
                 OPENBAG
                    |
             CLI INTERFACE
                    |
              CORE ENGINE
                    |
        +-----------+-----------+
        |           |           |
    GitHub       Repository    User
    Service      Processor     Profile
        |           |           |
        |       Code Parser     |
        |           |           |
        |        Chunking       |
        |           |           |
        |       Embeddings      |
        |           |           |
        |        ChromaDB       |
        |           |           |
        +-----------+-----------+
                    |
                RAG ENGINE
                    |
              LLM INTEGRATION
                    |
                 OLLAMA
                    |
             RESPONSE ENGINE
                    |
              TERMINAL OUTPUT
```

### Main Components

**1. CLI Layer**

Handles user commands and terminal interaction.

**2. GitHub Service**

Communicates with GitHub APIs to retrieve repository information and issues.

**3. Repository Processor**

Extracts, filters and processes repository files.

**4. Code Parser**

Uses code-aware parsing to understand source-code structure.

**5. Embedding Engine**

Converts processed repository content into vector representations.

**6. Vector Database**

Stores embeddings and associated repository metadata.

**7. RAG Engine**

Retrieves relevant repository context for user queries.

**8. LLM Integration**

Connects the application to local or external language models.

**9. Issue Intelligence Engine**

Analyses and classifies GitHub issues.

**10. Recommendation Engine**

Matches available issues with the developer's skill profile.

---

# 🛠️ Technology Stack

The initial technology choices are:

| Technology | Purpose |
|---|---|
| Python | Primary development language |
| Typer | CLI command management |
| Rich | Terminal formatting and interactive output |
| GitPython | Local Git repository interaction |
| PyGithub | GitHub API integration |
| Tree-sitter | Source-code parsing |
| LlamaIndex | RAG orchestration |
| Sentence Transformers | Embedding generation |
| ChromaDB | Vector database |
| Ollama | Local LLM inference |
| Pydantic | Data validation and configuration |
| Pytest | Automated testing |
| Ruff | Linting and formatting |

### Why Ollama?

OpenBag will initially prioritise local LLM inference.

Ollama allows developers to run supported language models locally without relying on an external LLM API.

OpenBag will communicate with Ollama through its local API.

This makes local-first operation possible while giving developers control over their model selection.

The architecture should also allow additional LLM providers in the future.

---

# 🔍 RAG Pipeline

RAG is one of the central components of OpenBag.

The intended pipeline:

```mermaid
flowchart TD
    A["Repository Files"] --> B["File Filtering"]
    B --> C["Code Parsing"]
    C --> D["Chunking"]
    D --> E["Embedding Model"]
    E --> F["Vector Database"]

    G["Developer Query"] --> H["Query Embedding"]
    H --> I["Similarity Search"]
    F --> I
    I --> J["Retrieve Relevant Context"]
    J --> K["Prompt Construction"]
    K --> L["LLM"]
    L --> M["Generated Answer"]
```

### Important considerations

- Avoid indexing unnecessary files.
- Exclude `.git`, virtual environments and generated build directories.
- Preserve file paths and source metadata.
- Support multiple programming languages.
- Avoid splitting code in ways that destroy important context.
- Provide source references in generated responses.
- Avoid sending entire repositories to the LLM.

The initial implementation will use conventional chunking and semantic retrieval. More advanced code-aware retrieval can be introduced incrementally.

---

# 🎯 Issue Classification

Issue classification will be one of OpenBag's distinguishing features.

The system should not classify an issue solely by its GitHub labels.

For example, an issue labelled `good first issue` might still require understanding a complicated part of the codebase.

OpenBag will combine GitHub metadata with repository context.

### Proposed analysis process

```mermaid
flowchart TD
    A["Fetch Open Issues"] --> B["Read Issue Description"]
    B --> C["Analyse Labels and Comments"]
    C --> D["Retrieve Relevant Code Context"]
    D --> E["Analyse Technical Requirements"]
    E --> F["Estimate Complexity"]
    F --> G["Classify Difficulty"]
    G --> H["Generate Explanation"]
    H --> I["Recommend to Developer"]
```

### Expected output

```text
Issue #42: Configuration Validation Bug

Difficulty: Beginner

Required Skills:
- Python
- Basic debugging
- Unit testing

Relevant Files:
- config.py
- validator.py

Estimated Complexity:
Low

Why this classification?
The issue appears to involve isolated
input validation logic.

Suggested Starting Point:
Understand the existing validation
functions and reproduce the reported bug.
```

This is an illustrative example, not an actual issue.

---

# 📁 Project Structure

The planned project structure:

```text
openbag/
│
├── openbag/
│   │
│   ├── cli/
│   │   ├── __init__.py
│   │   └── commands.py
│   │
│   ├── github/
│   │   ├── __init__.py
│   │   ├── client.py
│   │   ├── repositories.py
│   │   └── issues.py
│   │
│   ├── repository/
│   │   ├── __init__.py
│   │   ├── loader.py
│   │   ├── parser.py
│   │   └── chunker.py
│   │
│   ├── embeddings/
│   │   ├── __init__.py
│   │   └── generator.py
│   │
│   ├── vectorstore/
│   │   ├── __init__.py
│   │   └── chroma.py
│   │
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── retriever.py
│   │   └── pipeline.py
│   │
│   ├── llm/
│   │   ├── __init__.py
│   │   └── ollama.py
│   │
│   ├── intelligence/
│   │   ├── __init__.py
│   │   ├── repository_analyzer.py
│   │   └── issue_classifier.py
│   │
│   ├── recommendations/
│   │   ├── __init__.py
│   │   └── engine.py
│   │
│   ├── config.py
│   └── main.py
│
├── tests/
│
├── docs/
│
├── .env.example
├── .gitignore
├── LICENSE
├── README.md
└── pyproject.toml
```

The structure may evolve as development progresses.

---

# 🗺️ Development Roadmap

OpenBag will be developed in eight major phases.

Each phase will have its own GitHub milestone and individual development issues.

## Phase 1 — Project Foundation & CLI

**Goal:** Establish the project structure and working command-line interface.

Tasks:
- Set up Python project.
- Configure dependencies.
- Implement CLI using Typer.
- Add Rich terminal output.
- Implement initial commands.
- Add configuration management.

Expected result: A working OpenBag CLI foundation.

## Phase 2 — GitHub Integration

**Goal:** Connect OpenBag to GitHub.

Tasks:
- Integrate GitHub API.
- Accept GitHub repository URLs.
- Fetch repository metadata.
- Retrieve repository files.
- Fetch open issues.
- Support local Git repositories.

Expected result: OpenBag can retrieve repository information and issues.

## Phase 3 — Repository Processing

**Goal:** Prepare repositories for AI-based understanding.

Tasks:
- Implement repository file loading.
- Filter unnecessary files.
- Identify programming languages.
- Implement source-code parsing.
- Implement document and code chunking.
- Preserve file metadata.

Expected result: Repository content is ready for indexing.

## Phase 4 — RAG Pipeline

**Goal:** Build the retrieval system.

Tasks:
- Integrate embedding models.
- Generate embeddings.
- Configure ChromaDB.
- Store repository chunks.
- Implement semantic search.
- Retrieve relevant code context.

Expected result: OpenBag can retrieve relevant information from a repository.

## Phase 5 — LLM Integration

**Goal:** Connect the retrieval system to an LLM.

Tasks:
- Integrate Ollama.
- Implement model configuration.
- Connect retrieved context to the LLM.
- Design prompts.
- Handle inference errors.
- Support response generation.

Expected result: OpenBag can generate answers using retrieved repository context.

## Phase 6 — Repository Intelligence

**Goal:** Make repository understanding accessible through the CLI.

Tasks:
- Implement repository Q&A.
- Explain repository architecture.
- Explain functions and classes.
- Identify relevant source files.
- Generate file references.
- Improve contextual responses.

Expected result: Developers can interact with unfamiliar repositories through natural language.

## Phase 7 — Issue Intelligence

**Goal:** Understand and classify GitHub issues.

Tasks:
- Retrieve open issues.
- Analyse issue descriptions.
- Analyse labels and comments.
- Retrieve relevant code context.
- Estimate technical complexity.
- Classify issues by difficulty.
- Explain classification results.

Expected result: OpenBag can identify potential contribution opportunities.

## Phase 8 — Recommendation Engine & Release

**Goal:** Make OpenBag useful for individual developers.

Tasks:
- Implement developer skill profiles.
- Match skills with issue requirements.
- Generate personalised recommendations.
- Add recommendation filtering.
- Improve error handling.
- Write automated tests.
- Complete documentation.
- Prepare PyPI distribution.

Expected result: A usable first public release of OpenBag.

---

# 💻 Installation

> Installation instructions will be finalised once the first development version is ready.

### Prerequisites

- Python 3.10+
- Git
- Ollama (for local LLM inference)
- A supported local language model
- Linux environment

### Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/openbag.git

cd openbag
```

### Create a virtual environment

```bash
python -m venv .venv

source .venv/bin/activate
```

### Install development dependencies

```bash
pip install -e ".[dev]"
```

### Start Ollama

After installing Ollama and downloading a supported model:

```bash
ollama serve
```

Model selection and configuration will be handled through OpenBag's configuration system.

---

# ⚡ Usage

The following commands represent the planned CLI interface. They are not all implemented yet.

### Analyse a repository

```bash
openbag analyse .
```

### Analyse a GitHub repository

```bash
openbag analyse https://github.com/owner/repository
```

### Ask questions about a codebase

```bash
openbag ask "Explain the project architecture"
```

### Find beginner-friendly issues

```bash
openbag issues --level beginner
```

### Find intermediate-level issues

```bash
openbag issues --level intermediate
```

### Explain a particular issue

```bash
openbag explain-issue 42
```

### Get personalised recommendations

```bash
openbag recommend
```

---

# ⚙️ Configuration

OpenBag will provide configurable settings for:

- LLM provider.
- Ollama model.
- Embedding model.
- Vector database location.
- GitHub API authentication.
- Repository indexing settings.
- Retrieval configuration.
- Developer skill profile.

A sample `.env.example` file will be provided.

Sensitive credentials must never be committed to GitHub.

---

# 🚀 Future Improvements

Potential features beyond the initial release:

- VS Code extension.
- Support for additional LLM providers.
- Support for additional vector databases.
- Advanced code dependency analysis.
- Cross-file code relationship understanding.
- Repository change detection and incremental indexing.
- Support for GitLab repositories.
- Contribution guidance and implementation planning.
- Issue discussion summarisation.
- Pull request analysis.
- Multi-repository knowledge management.
- Advanced ranking of contribution opportunities.

These are future possibilities, not commitments for the initial release.

---

# 🤝 Contributing

OpenBag is intended to become an open-source project.

Contributions, suggestions, bug reports and feature requests are welcome.

If you would like to contribute:

1. Fork the repository.
2. Create a new feature branch.
3. Make your changes.
4. Run the test suite.
5. Submit a pull request.

Please open an issue before starting major changes so the proposed work can be discussed.

---

# 🔒 Privacy & Local-First Approach

OpenBag aims to prioritise local processing.

- Repository indexing should happen locally.
- Embeddings should be stored locally.
- ChromaDB should run locally by default.
- Ollama should handle local inference when configured.
- GitHub credentials should be stored securely.

When external LLM providers are used, retrieved repository context may be sent to those providers. Users should be able to understand and control this behaviour.

Private repository support will require appropriate GitHub authentication and careful credential handling.

---

# 📜 License

OpenBag is intended to be released under the MIT License.

See the `LICENSE` file for details.

---

# 🎒 Our Vision

Open-source development should be accessible to everyone, regardless of their experience level.

OpenBag aims to reduce the barrier between discovering an interesting open-source project and making your first meaningful contribution.

**Understand the code. Discover the issues. Start contributing.**

Made for developers, by developers.