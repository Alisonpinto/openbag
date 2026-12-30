# Architecture Map: Alisonpinto/openbag

## 1. Repository Overview

Repository `Alisonpinto/openbag` contains 52 processed files, 2 detected entry point(s), and 125 internal module relationship(s).

## 2. Directory Tree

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
├── LICENSE
├── pyproject.toml
├── README.md
└── THE_PLAN.md
```

## 3. Detected Languages & Technologies

- **Languages**: python (45), markdown (3), text (1), toml (1)
- **Frameworks**: Pydantic
- **Package Managers**: pip
- **Build Tools**: setuptools

## 4. Important Modules

| Module | Role | Evidence |
|---|---|---|
| `pyproject.toml` | build_dependency | Dependency or lockfile manifest |
| `openbag/cli/__init__.py` | cli | CLI command or terminal interface module |
| `openbag/cli/commands.py` | cli | CLI command or terminal interface module |
| `openbag/cli/interactive.py` | cli | CLI command or terminal interface module |
| `openbag/cli/streaming.py` | cli | CLI command or terminal interface module |
| `openbag/config.py` | configuration | Application configuration and settings |
| `openbag/intelligence/__init__.py` | service | Core domain or AI processing pipeline |
| `openbag/intelligence/issue_classifier.py` | service | Core domain or AI processing pipeline |
| `openbag/intelligence/repository_analyzer.py` | service | Core domain or AI processing pipeline |
| `openbag/intelligence/technology_detector.py` | service | Core domain or AI processing pipeline |
| `openbag/llm/__init__.py` | service | Core domain or AI processing pipeline |
| `openbag/llm/ollama.py` | service | Core domain or AI processing pipeline |
| `openbag/llm/prompts.py` | service | Core domain or AI processing pipeline |
| `openbag/main.py` | entry_point | Detected application entry point |
| `openbag/rag/__init__.py` | service | Core domain or AI processing pipeline |
| `openbag/rag/citations.py` | service | Core domain or AI processing pipeline |
| `openbag/rag/conversation.py` | service | Core domain or AI processing pipeline |
| `openbag/rag/pipeline.py` | service | Core domain or AI processing pipeline |
| `openbag/rag/retriever.py` | service | Core domain or AI processing pipeline |
| `openbag/recommendations/engine.py` | service | Core domain or AI processing pipeline |
| `openbag/vectorstore/__init__.py` | storage | Database or vector store integration |
| `openbag/vectorstore/chroma.py` | storage | Database or vector store integration |
| `tests/test_citations_and_retrieval.py` | test | Automated test module |
| `tests/test_cli.py` | test | Automated test module |
| `tests/test_config.py` | test | Automated test module |
| `tests/test_conversation.py` | test | Automated test module |
| `tests/test_github.py` | test | Automated test module |
| `tests/test_intelligence.py` | test | Automated test module |
| `tests/test_interactive.py` | test | Automated test module |
| `tests/test_llm.py` | test | Automated test module |

## 5. Application Entry Points

- `openbag -> openbag.main:app` (console_script, **confirmed**): Declared in pyproject.toml [project.scripts]
- `openbag/main.py` (framework_startup, **likely**): Conventional Python startup filename 'main.py'

## 6. Internal Module Relationships

- `openbag/cli/__init__.py` -> `openbag/cli/commands.py` (import)
- `openbag/cli/__init__.py` -> `openbag/cli/interactive.py` (import)
- `openbag/cli/commands.py` -> `openbag/__init__.py` (import)
- `openbag/cli/commands.py` -> `openbag/cli/streaming.py` (import)
- `openbag/cli/commands.py` -> `openbag/config.py` (import)
- `openbag/cli/commands.py` -> `openbag/github/__init__.py` (import)
- `openbag/cli/commands.py` -> `openbag/intelligence/__init__.py` (import)
- `openbag/cli/commands.py` -> `openbag/llm/__init__.py` (import)
- `openbag/cli/commands.py` -> `openbag/rag/__init__.py` (import)
- `openbag/cli/commands.py` -> `openbag/recommendations/__init__.py` (import)
- `openbag/cli/commands.py` -> `openbag/repository/__init__.py` (import)
- `openbag/cli/interactive.py` -> `openbag/__init__.py` (import)
- `openbag/cli/interactive.py` -> `openbag/cli/streaming.py` (import)
- `openbag/cli/interactive.py` -> `openbag/config.py` (import)
- `openbag/cli/interactive.py` -> `openbag/github/__init__.py` (import)
- `openbag/cli/interactive.py` -> `openbag/intelligence/__init__.py` (import)
- `openbag/cli/interactive.py` -> `openbag/llm/__init__.py` (import)
- `openbag/cli/interactive.py` -> `openbag/rag/__init__.py` (import)
- `openbag/cli/streaming.py` -> `openbag/llm/__init__.py` (import)
- `openbag/embeddings/__init__.py` -> `openbag/embeddings/generator.py` (import)
- `openbag/embeddings/generator.py` -> `openbag/config.py` (import)
- `openbag/github/__init__.py` -> `openbag/github/client.py` (import)
- `openbag/github/__init__.py` -> `openbag/github/issues.py` (import)
- `openbag/github/__init__.py` -> `openbag/github/repositories.py` (import)
- `openbag/github/client.py` -> `openbag/config.py` (import)
- `openbag/github/issues.py` -> `openbag/github/client.py` (import)
- `openbag/github/repositories.py` -> `openbag/github/client.py` (import)
- `openbag/intelligence/__init__.py` -> `openbag/intelligence/issue_classifier.py` (import)
- `openbag/intelligence/__init__.py` -> `openbag/intelligence/repository_analyzer.py` (import)
- `openbag/intelligence/__init__.py` -> `openbag/intelligence/technology_detector.py` (import)
- `openbag/intelligence/issue_classifier.py` -> `openbag/config.py` (import)
- `openbag/intelligence/issue_classifier.py` -> `openbag/github/issues.py` (import)
- `openbag/intelligence/issue_classifier.py` -> `openbag/llm/__init__.py` (import)
- `openbag/intelligence/issue_classifier.py` -> `openbag/rag/__init__.py` (import)
- `openbag/intelligence/repository_analyzer.py` -> `openbag/intelligence/__init__.py` (import)
- `openbag/intelligence/repository_analyzer.py` -> `openbag/intelligence/technology_detector.py` (import)
- `openbag/intelligence/repository_analyzer.py` -> `openbag/llm/__init__.py` (import)
- `openbag/intelligence/repository_analyzer.py` -> `openbag/rag/__init__.py` (import)
- `openbag/intelligence/repository_analyzer.py` -> `openbag/repository/__init__.py` (import)
- `openbag/intelligence/repository_analyzer.py` -> `openbag/vectorstore/__init__.py` (import)
- ... (85 more relationships)

## 7. Architecture Diagram

```mermaid
flowchart TD
    %% Note: Diagram limited to top 25 of 45 modules
    openbag___init___py["openbag/__init__.py"]
    openbag_cli_commands_py["openbag/cli/commands.py"]
    openbag_cli_interactive_py["openbag/cli/interactive.py"]
    openbag_cli_streaming_py["openbag/cli/streaming.py"]
    openbag_config_py["openbag/config.py"]
    openbag_github___init___py["openbag/github/__init__.py"]
    openbag_github_client_py["openbag/github/client.py"]
    openbag_intelligence___init___py["openbag/intelligence/__init__.py"]
    openbag_intelligence_issue_classifier_py["openbag/intelligence/issue_classifier.py"]
    openbag_intelligence_repository_analyzer_py["openbag/intelligence/repository_analyzer.py"]
    openbag_llm___init___py["openbag/llm/__init__.py"]
    openbag_main_py["openbag/main.py"]
    openbag_rag___init___py["openbag/rag/__init__.py"]
    openbag_rag_pipeline_py["openbag/rag/pipeline.py"]
    openbag_rag_retriever_py["openbag/rag/retriever.py"]
    openbag_repository___init___py["openbag/repository/__init__.py"]
    openbag_repository_chunker_py["openbag/repository/chunker.py"]
    openbag_repository_loader_py["openbag/repository/loader.py"]
    openbag_vectorstore___init___py["openbag/vectorstore/__init__.py"]
    openbag_vectorstore_chroma_py["openbag/vectorstore/chroma.py"]
    tests_test_citations_and_retrieval_py["tests/test_citations_and_retrieval.py"]
    tests_test_cli_py["tests/test_cli.py"]
    tests_test_conversation_py["tests/test_conversation.py"]
    tests_test_intelligence_py["tests/test_intelligence.py"]
    tests_test_interactive_py["tests/test_interactive.py"]
    openbag_cli_commands_py --> openbag___init___py
    openbag_cli_commands_py --> openbag_cli_streaming_py
    openbag_cli_commands_py --> openbag_config_py
    openbag_cli_commands_py --> openbag_github___init___py
    openbag_cli_commands_py --> openbag_intelligence___init___py
    openbag_cli_commands_py --> openbag_llm___init___py
    openbag_cli_commands_py --> openbag_rag___init___py
    openbag_cli_commands_py --> openbag_repository___init___py
    openbag_cli_interactive_py --> openbag___init___py
    openbag_cli_interactive_py --> openbag_cli_streaming_py
    openbag_cli_interactive_py --> openbag_config_py
    openbag_cli_interactive_py --> openbag_github___init___py
    openbag_cli_interactive_py --> openbag_intelligence___init___py
    openbag_cli_interactive_py --> openbag_llm___init___py
    openbag_cli_interactive_py --> openbag_rag___init___py
    openbag_cli_streaming_py --> openbag_llm___init___py
    openbag_github___init___py --> openbag_github_client_py
    openbag_github_client_py --> openbag_config_py
    openbag_intelligence___init___py --> openbag_intelligence_issue_classifier_py
    openbag_intelligence___init___py --> openbag_intelligence_repository_analyzer_py
    openbag_intelligence_issue_classifier_py --> openbag_config_py
    openbag_intelligence_issue_classifier_py --> openbag_llm___init___py
    openbag_intelligence_issue_classifier_py --> openbag_rag___init___py
    openbag_intelligence_repository_analyzer_py --> openbag_intelligence___init___py
    openbag_intelligence_repository_analyzer_py --> openbag_llm___init___py
    openbag_intelligence_repository_analyzer_py --> openbag_rag___init___py
    openbag_intelligence_repository_analyzer_py --> openbag_repository___init___py
    openbag_intelligence_repository_analyzer_py --> openbag_vectorstore___init___py
    openbag_main_py --> openbag___init___py
    openbag_main_py --> openbag_cli_commands_py
    openbag_main_py --> openbag_cli_interactive_py
    openbag_rag___init___py --> openbag_rag_pipeline_py
    openbag_rag___init___py --> openbag_rag_retriever_py
    openbag_rag_pipeline_py --> openbag_llm___init___py
    openbag_rag_pipeline_py --> openbag_rag_retriever_py
    openbag_rag_pipeline_py --> openbag_repository_chunker_py
    openbag_rag_pipeline_py --> openbag_vectorstore_chroma_py
    openbag_rag_retriever_py --> openbag_config_py
    openbag_rag_retriever_py --> openbag_repository_chunker_py
    openbag_rag_retriever_py --> openbag_vectorstore_chroma_py
    openbag_repository___init___py --> openbag_repository_chunker_py
    openbag_repository___init___py --> openbag_repository_loader_py
    openbag_repository_chunker_py --> openbag_repository_loader_py
    openbag_repository_loader_py --> openbag_config_py
    openbag_repository_loader_py --> openbag_github_client_py
    openbag_vectorstore___init___py --> openbag_vectorstore_chroma_py
    openbag_vectorstore_chroma_py --> openbag_config_py
    openbag_vectorstore_chroma_py --> openbag_repository_chunker_py
    tests_test_citations_and_retrieval_py --> openbag_llm___init___py
    tests_test_citations_and_retrieval_py --> openbag_rag___init___py
    tests_test_citations_and_retrieval_py --> openbag_repository___init___py
    tests_test_citations_and_retrieval_py --> openbag_vectorstore___init___py
    tests_test_cli_py --> openbag___init___py
    tests_test_cli_py --> openbag_github___init___py
    tests_test_cli_py --> openbag_intelligence___init___py
    tests_test_cli_py --> openbag_llm___init___py
    tests_test_cli_py --> openbag_main_py
    tests_test_cli_py --> openbag_rag___init___py
    tests_test_cli_py --> openbag_repository___init___py
    tests_test_cli_py --> openbag_vectorstore___init___py
    tests_test_conversation_py --> openbag_llm___init___py
    tests_test_conversation_py --> openbag_rag___init___py
    tests_test_conversation_py --> openbag_repository___init___py
    tests_test_conversation_py --> openbag_vectorstore___init___py
    tests_test_intelligence_py --> openbag_config_py
    tests_test_intelligence_py --> openbag_github___init___py
    tests_test_intelligence_py --> openbag_intelligence___init___py
    tests_test_intelligence_py --> openbag_llm___init___py
    tests_test_intelligence_py --> openbag_rag___init___py
    tests_test_intelligence_py --> openbag_repository___init___py
    tests_test_intelligence_py --> openbag_vectorstore___init___py
    tests_test_interactive_py --> openbag___init___py
    tests_test_interactive_py --> openbag_cli_interactive_py
    tests_test_interactive_py --> openbag_cli_streaming_py
    tests_test_interactive_py --> openbag_intelligence___init___py
    tests_test_interactive_py --> openbag_llm___init___py
    tests_test_interactive_py --> openbag_main_py
    tests_test_interactive_py --> openbag_vectorstore___init___py
```

## 8. Limitations & Warnings

- Mermaid diagram capped at 25 nodes for readability.
