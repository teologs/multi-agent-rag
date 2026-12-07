"""FastAPI application entry point.

Run locally with ``uv run poe dev`` and open http://localhost:8000/docs.
"""

from fastapi import FastAPI

app = FastAPI(
    title="Multi-Agent RAG",
    description="Query routing and answer synthesis over multiple domain knowledge bases.",
    version="0.1.0",
)


@app.get("/health", tags=["system"])
async def health() -> dict[str, str]:
    """Liveness check. Dependency checks (Postgres, OpenAI) are added later in It0."""
    return {"status": "ok"}
