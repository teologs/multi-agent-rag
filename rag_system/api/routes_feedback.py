"""Feedback and metrics endpoints.

``POST /feedback`` records a rating and what was wrong. A user who gives a thumbs-down can flag a
numbered source of the answer or the answer as a whole; the user never names an agent or a
domain. Flagging a source ``incorrect`` lowers the learned weight of that document; the rest is
stored for the offline review. ``GET /metrics`` reports performance computed from the query log,
plus the documents users flagged, the documents now trusted less and the comments (user text, so
it needs the admin key when one is set).
"""

from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request

from rag_system.api.routes_documents import AdminDep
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


@router.post("/feedback", status_code=HTTP_ACCEPTED)
async def post_feedback(body: FeedbackSubmission, service: FeedbackDep) -> FeedbackResult:
    """Rate an answer (``up`` or ``down``); on ``down``, flag what was wrong.

    ``flags`` is a list of ``{"flag", "marker"}``: ``incorrect`` and ``not_relevant`` refer to
    a source by the ``[marker]`` the answer shows; ``missing_information`` and
    ``did_not_answer`` are about the whole answer and take no marker. Only ``incorrect`` has an
    effect: it lowers the learned weight of that document (and its confidence and conflict
    score with it). Everything else, the ``comment`` included, is stored for the offline review
    and a human. ``wrong_or_outdated``, the old name of ``incorrect``, is still accepted.
    Routing is not learned from feedback (the routing guard finds a missed domain while the
    question is answered). ``domains`` is the expert path that names domains directly.

    A second feedback for the same ``query_id`` replaces the first (its credit is reversed
    first). 404: unknown query id. 422: flags on an ``up`` rating, a marker the answer does not
    have, or nothing to attribute the feedback to, with the problems listed.
    """
    return await service.submit(body)


@router.get("/metrics", tags=["system"], dependencies=[AdminDep])
async def get_metrics(
    metrics: MetricsDep, since: Annotated[Since, Query()] = "all"
) -> MetricsReport:
    """Per-agent and overall performance for ``24h``, ``7d`` or ``all`` time.

    Computed with SQL aggregates over the query log; an empty log gives zeros. Also lists the
    documents users flagged most often, the documents now trusted less (learned weight below
    1.0, whatever the period) and the latest comments, for a human to review. Requires the
    ``X-Admin-Key`` header when ``ADMIN_API_KEY`` is set.
    """
    return await metrics.report(since)
