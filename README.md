# Multi-Agent RAG

A multi-agent RAG system (query classifier, three domain agents, orchestrator, vector store
manager) built with FastAPI and LangGraph. Work in progress.

## Setup

Prerequisites: [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 for you).

```bash
uv sync            # create .venv and install locked dependencies
uv run poe dev     # start the API with auto-reload on http://localhost:8000
uv run poe test    # run tests
uv run poe lint    # ruff check
uv run poe fmt     # ruff format
uv run poe reqs    # regenerate requirements.txt from uv.lock
```

Open http://localhost:8000/docs for the interactive API docs.
