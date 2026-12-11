"""FastAPI application: wiring, request ids and error handling.

Run locally with ``uv run poe dev`` and open http://localhost:8000/docs.
"""

import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response

from rag_system.api.errors import register_error_handlers
from rag_system.api.routes import router
from rag_system.api.routes_documents import router as documents_router
from rag_system.api.routes_documents import warn_if_open
from rag_system.api.routes_feedback import router as feedback_router
from rag_system.api.routes_ui import mount_ui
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
# One line per request; a log platform can alert on its status and duration fields.
access_logger = logging.getLogger("rag_system.api.access")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Build the long-lived objects once; fail fast on bad configuration."""
    settings = get_settings()  # raises ValidationError if a required value is missing
    configure_logging(settings.log_level, settings.log_format)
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
mount_ui(app)


@app.middleware("http")
async def attach_query_id(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Give every request an id (logs, ``X-Query-ID``, response body) and log one access line.

    The access line carries the method, the path (never the query string), the status and the
    duration in milliseconds, as text and as fields of the JSON format. The query text is not in
    it: user text goes to the query log, which has a retention policy.
    """
    query_id = str(uuid.uuid4())
    request.state.query_id = query_id
    token = query_id_var.set(query_id)
    started = time.perf_counter()
    status = 500  # what the client gets if the handler raises past the error handlers
    try:
        response = await call_next(request)
        status = response.status_code
    finally:
        duration_ms = round((time.perf_counter() - started) * 1000, 1)
        access_logger.info(
            "%s %s %d %.0f ms",
            request.method,
            request.url.path,
            status,
            duration_ms,
            extra={
                "method": request.method,
                "path": request.url.path,
                "status": status,
                "duration_ms": duration_ms,
            },
        )
        query_id_var.reset(token)
    response.headers["X-Query-ID"] = query_id
    return response
