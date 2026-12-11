"""HTTP routes. They validate input and delegate; all logic lives in the orchestrator."""

import asyncio
import time
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel, Field, field_validator

from rag_system import health as health_checks
from rag_system.api.errors import RETRY_AFTER_S, ApiError
from rag_system.config import Settings, get_settings
from rag_system.orchestrator import Orchestrator
from rag_system.pipeline import PRESET_SUMMARIES, PRESETS, PipelineFlags, check_preset
from rag_system.query_log import QueryLogger
from rag_system.schemas import QueryResponse

router = APIRouter()

SettingsDep = Annotated[Settings, Depends(get_settings)]


def get_orchestrator(request: Request) -> Orchestrator:
    """The orchestrator built at startup (tests replace this dependency)."""
    orchestrator: Orchestrator = request.app.state.orchestrator
    return orchestrator


OrchestratorDep = Annotated[Orchestrator, Depends(get_orchestrator)]


def get_query_logger(request: Request) -> QueryLogger | None:
    """The query logger, or None when the application runs without learning (tests)."""
    learning = getattr(request.app.state, "learning", None)
    logger: QueryLogger | None = learning.query_logger if learning else None
    return logger


QueryLoggerDep = Annotated[QueryLogger | None, Depends(get_query_logger)]


class HealthReport(BaseModel):
    """Result of the dependency checks behind ``GET /health``."""

    status: Literal["ok", "degraded"]
    checks: dict[str, str]


class PresetOut(BaseModel):
    """One RAG pipeline preset: its name, a one-line summary and the flags it sets."""

    name: str
    summary: str
    flags: PipelineFlags


class PresetsOut(BaseModel):
    """The presets a request can choose with ``preset``, and the one used when it names none."""

    default: str
    presets: list[PresetOut]


class QueryRequest(BaseModel):
    """Body of ``POST /query``."""

    query: str
    debug: bool = False
    preset: str | None = Field(
        default=None,
        description="RAG pipeline preset for this request (see pipeline.PRESETS); "
        "omitted: the configured default",
    )

    @field_validator("preset")
    @classmethod
    def _known_preset(cls, value: str | None) -> str | None:
        return None if value is None else check_preset(value)

    @field_validator("query")
    @classmethod
    def _valid_length(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be empty")
        limit = get_settings().max_query_chars
        if len(value) > limit:
            raise ValueError(f"must be at most {limit} characters")
        return value


@router.get("/health", tags=["system"])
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


@router.get("/presets", tags=["query"])
async def presets(settings: SettingsDep) -> PresetsOut:
    """The pipeline presets that ``POST /query`` accepts, and the configured default."""
    return PresetsOut(
        default=settings.pipeline_preset,
        presets=[
            PresetOut(name=name, summary=PRESET_SUMMARIES[name], flags=flags)
            for name, flags in PRESETS.items()
        ],
    )


@router.post("/query", tags=["query"])
async def query(
    body: QueryRequest,
    request: Request,
    orchestrator: OrchestratorDep,
    settings: SettingsDep,
    query_logger: QueryLoggerDep,
) -> QueryResponse:
    """Answer a question from the knowledge bases, with numbered citations.

    - A domain that fails only degrades the answer (still 200, see ``domains``).
    - 503: every domain that was needed failed. 504: the run exceeded the time limit.
    """
    started = time.perf_counter()
    try:
        async with asyncio.timeout(settings.request_timeout_s) as limit:
            result = await orchestrator.run(
                body.query, debug=body.debug, query_id=request.state.query_id, preset=body.preset
            )
    except TimeoutError:
        if not limit.expired():
            raise  # a timeout from inside the run, not our limit
        if query_logger is not None:  # the run was cancelled: log what is known
            await query_logger.log_failure(
                request.state.query_id,
                body.query,
                504,
                int((time.perf_counter() - started) * 1000),
            )
        raise ApiError(
            504, "timeout", f"The request took longer than {settings.request_timeout_s:g}s."
        ) from None
    if result.all_agents_failed():
        raise ApiError(
            503,
            "knowledge_base_unavailable",
            "The knowledge bases needed for this question are unavailable. Try again shortly.",
            headers={"Retry-After": RETRY_AFTER_S},
        )
    return result
