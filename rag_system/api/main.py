"""FastAPI application entry point.

Run locally with ``uv run poe dev`` and open http://localhost:8000/docs.
"""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Response
from pydantic import BaseModel

from rag_system import health as health_checks
from rag_system.config import Settings, get_settings
from rag_system.utils import configure_logging

logger = logging.getLogger(__name__)

SettingsDep = Annotated[Settings, Depends(get_settings)]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Fail fast on bad configuration, then configure logging."""
    settings = get_settings()  # raises ValidationError if a required value is missing
    configure_logging(settings.log_level)
    app.state.settings = settings
    logger.info("API started")
    yield


app = FastAPI(
    title="Multi-Agent RAG",
    description="Query routing and answer synthesis over multiple domain knowledge bases.",
    version="0.1.0",
    lifespan=lifespan,
)


class HealthReport(BaseModel):
    status: Literal["ok", "degraded"]
    checks: dict[str, str]


@app.get("/health", tags=["system"])
async def health(response: Response, settings: SettingsDep, deep: bool = False) -> HealthReport:
    """Check dependencies: 200 if all are ok, 503 if any failed.

    The checks run concurrently. ``deep=true`` also checks OpenAI (lists models; no tokens
    spent, but not for every poll).
    """
    jobs = [health_checks.check_database(settings.postgres_dsn)]
    if deep:
        jobs.append(health_checks.check_openai(settings.openai_api_key))
    checks: dict[str, str] = {}
    for result in await asyncio.gather(*jobs):
        checks |= result
    ok = all(value == "ok" for value in checks.values())
    if not ok:
        response.status_code = 503
    return HealthReport(status="ok" if ok else "degraded", checks=checks)
