"""Feedback and metrics endpoints.

``POST /feedback`` turns a rating (and optional per-domain verdicts) into reliability updates;
``GET /metrics`` reports performance computed from the query log.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request

from rag_system.config import Settings, get_settings
from rag_system.feedback import FeedbackResult, FeedbackService, FeedbackSubmission
from rag_system.log_store import MetricsRepository, Since
from rag_system.records import MetricsReport

router = APIRouter(tags=["feedback"])
HTTP_ACCEPTED = 202


def get_feedback_service(request: Request) -> FeedbackService:
    """The feedback service built at startup (tests replace this dependency)."""
    service: FeedbackService = request.app.state.learning.feedback
    return service


def get_metrics_repository(request: Request) -> MetricsRepository:
    """The metrics reader built at startup (tests replace this dependency)."""
    metrics: MetricsRepository = request.app.state.learning.metrics
    return metrics


FeedbackDep = Annotated[FeedbackService, Depends(get_feedback_service)]
MetricsDep = Annotated[MetricsRepository, Depends(get_metrics_repository)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


@router.post("/feedback", status_code=HTTP_ACCEPTED)
async def post_feedback(body: FeedbackSubmission, service: FeedbackDep) -> FeedbackResult:
    """Rate an answer; optionally judge single domains or name a domain that was missing.

    A second feedback for the same ``query_id`` replaces the first (its credit is reversed
    first). 404: unknown query id. 422: nothing to attribute the feedback to, with the
    problems listed.
    """
    return await service.submit(body)


@router.get("/metrics", tags=["system"])
async def get_metrics(
    metrics: MetricsDep, settings: SettingsDep, since: Annotated[Since, Query()] = "all"
) -> MetricsReport:
    """Per-agent and overall performance for ``24h``, ``7d`` or ``all`` time.

    Computed with SQL aggregates over the query log; an empty log gives zeros.
    """
    fallback = settings.llm_fallback_model
    fallbacks = [] if fallback == settings.llm_primary_model else [fallback]
    return await metrics.report(since, fallbacks)
