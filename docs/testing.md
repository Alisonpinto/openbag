# OpenBag Testing Guide

OpenBag separates fast, offline unit tests from multi-component integration tests and optional live service tests.

## Test Organization

- **Unit tests (`tests/test_*.py`)**: Test individual modules (`config`, `github`, `repository`, `rag`, `llm`, `intelligence`, `recommendations`, `cli`, `completer`, `setup`) with mocks and deterministic offline embedders.
- **Integration tests (`tests/integration/`)**: Verify end-to-end workflows across multiple components (`Repository -> Parser -> Chunker -> ChromaDB -> RAG -> Ollama`, `ContributionWorkflow`, `Interactive` session, and `Offline` mode).

## Pytest Markers

Configured in `pyproject.toml`:

- `integration`: Multi-component integration tests.
- `live`: Tests requiring live external services (Ollama or GitHub).
- `ollama`: Live tests targeting a running Ollama server.
- `github`: Live read-only tests targeting the GitHub API.

## Running Tests

### Run all offline tests (unit + mocked integration; live tests skip if services are unavailable)
```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -v
```

### Run only mocked integration tests (no network or Ollama required)
```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -m "integration and not live" -v
```

### Run all integration tests
```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -m integration -v
```

### Run live Ollama integration tests
Start Ollama (`ollama serve`) and ensure a model is pulled (`ollama pull llama3.2`), then run:
```bash
OPENBAG_TEST_OLLAMA_MODEL=llama3.2 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -m ollama -v
```

### Run live GitHub integration tests (read-only)
```bash
OPENBAG_TEST_GITHUB_REPO=octocat/Hello-World PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -m github -v
```
Optionally set `OPENBAG_GITHUB_TOKEN` to avoid unauthenticated rate limits.

## Troubleshooting

- **Live Ollama tests skipped**: Ensure `ollama serve` is running and `OPENBAG_TEST_OLLAMA_MODEL` is installed (`ollama list`).
- **Live GitHub tests skipped**: Check internet connectivity or set `OPENBAG_GITHUB_TOKEN` if you hit GitHub's unauthenticated rate limit.
- **Embedding model test skipped**: `test_optional_local_sentence_transformer_embedding` only runs if `BAAI/bge-small-en-v1.5` is already cached locally (`HF_HOME`), never downloading models during `pytest`.
