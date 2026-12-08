"""FastAPI application: wiring, request ids and error handling.

Run locally with ``uv run poe dev`` and open http://localhost:8000/docs.
"""

import logging
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response

from rag_system.api.errors import register_error_handlers
from rag_system.api.routes import router
from rag_system.api.routes_documents import router as documents_router
from rag_system.api.routes_documents import warn_if_open
from rag_system.api.routes_feedback import router as feedback_router
from rag_system.config import get_settings
from rag_system.utils import configure_logging, configure_tracing, query_id_var
from rag_system.wiring import (
    create_connections,
    create_knowledge_base,
    create_learning,
    create_orchestrator,
    create_vector_store,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Build the long-lived objects once; fail fast on bad configuration."""
    settings = get_settings()  # raises ValidationError if a required value is missing
    configure_logging(settings.log_level)
    configure_tracing(settings)
    # The store opens its connection pool on first use, so the API starts (and /health can
    # report the problem) even while Postgres is down.
    store = create_vector_store(settings)
    app.state.settings = settings
    connections = create_connections(settings)
    app.state.knowledge_base = create_knowledge_base(settings, store)
    warn_if_open(settings)
    app.state.learning = create_learning(settings, connections)
    app.state.orchestrator = create_orchestrator(settings, store, connections, app.state.learning)
    logger.info("API started")
    try:
        yield
    finally:
        await store.close()
        await connections.close()


app = FastAPI(
    title="Multi-Agent RAG",
    description="Query routing and answer synthesis over multiple domain knowledge bases.",
    version="0.1.0",
    lifespan=lifespan,
)
register_error_handlers(app)
app.include_router(router)
app.include_router(documents_router)
app.include_router(feedback_router)


@app.middleware("http")
async def attach_query_id(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Give every request an id: in the logs, in ``X-Query-ID`` and in the response body."""
    query_id = str(uuid.uuid4())
    request.state.query_id = query_id
    token = query_id_var.set(query_id)
    try:
        response = await call_next(request)
    finally:
        query_id_var.reset(token)
    response.headers["X-Query-ID"] = query_id
    return response
