"""Feedback: validation, credit assignment, and the cached readers of what it taught.

``FeedbackService.submit`` is the one write path: it validates the feedback against the logged
query, turns it into credit (``learning.credit_assignment``) and hands everything to the
repository, which applies it in one transaction. ``CachedWeightProvider`` and
``CachedRoutingHints`` are the read side used while answering: they re-read the database at most
every ``ttl_s`` seconds and, if a read fails, keep the last known values (or none), so learning
can never fail a query.
"""

import logging
import time
from collections.abc import Callable, Mapping
from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints

from rag_system.errors import InvalidFeedback, QueryNotFound
from rag_system.learning import credit_assignment
from rag_system.log_store import (
    FeedbackRepository,
    QueryLogRepository,
    RoutingFeedbackRepository,
    WeightReader,
    WeightRepository,
)
from rag_system.models import Domain
from rag_system.records import DomainLog, DomainVerdict, FeedbackOutcome, FeedbackRecord, Rating
from rag_system.utils import log_contained_failure

logger = logging.getLogger(__name__)

MAX_COMMENT_CHARS = 1000


class FeedbackSubmission(BaseModel):
    """What a user sends about one answer."""

    query_id: str
    rating: Rating
    domains: list[DomainVerdict] = Field(default_factory=list)
    missing_domains: list[Domain] = Field(default_factory=list)
    comment: Annotated[str, StringConstraints(max_length=MAX_COMMENT_CHARS)] | None = None


class FeedbackResult(BaseModel):
    """What the API returns: whether the feedback is new, and the weights afterwards."""

    status: FeedbackOutcome
    weights: dict[str, float]


class CachedWeightProvider:
    """Reliability weights from the database, re-read at most every ``ttl_s`` seconds.

    A failed read keeps the last known weights, or 1.0 for every domain when there are none.
    """

    def __init__(
        self,
        repository: WeightReader,
        *,
        ttl_s: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._repository = repository
        self._ttl_s = ttl_s
        self._clock = clock
        self._weights: dict[str, float] = {}
        self._read_at: float | None = None

    def invalidate(self) -> None:
        """Make the next call read the database (after this process changed the weights)."""
        self._read_at = None

    async def weights(self) -> dict[str, float]:
        """The current weights; never raises."""
        now = self._clock()
        if self._read_at is not None and now - self._read_at < self._ttl_s:
            return self._weights
        try:
            self._weights = await self._repository.get_all()
        except Exception:  # containment boundary: weights only refine the scores
            log_contained_failure(
                logger, "Reading the reliability weights failed; keeping the last known"
            )
        self._read_at = now  # also after a failure, so a down database is not hammered
        return self._weights


class CachedRoutingHints:
    """The domains users say are often missing, cached like the weights.

    A domain is hinted once its bias reaches ``threshold``. ``threshold=None`` hints nothing.
    """

    def __init__(
        self,
        repository: RoutingFeedbackRepository,
        *,
        threshold: float | None,
        ttl_s: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._repository = repository
        self._threshold = threshold
        self._ttl_s = ttl_s
        self._clock = clock
        self._hinted: list[Domain] = []
        self._read_at: float | None = None

    async def hinted_domains(self) -> list[Domain]:
        """Domains whose bias is at or above the threshold; never raises."""
        if self._threshold is None:
            return []
        now = self._clock()
        if self._read_at is not None and now - self._read_at < self._ttl_s:
            return self._hinted
        try:
            bias = await self._repository.get_all()
            self._hinted = sorted(
                (Domain(d) for d, b in bias.items() if b >= self._threshold and d in Domain),
                key=lambda d: d.value,
            )
        except Exception:  # containment boundary: a hint is optional
            log_contained_failure(
                logger, "Reading the routing bias failed; keeping the last known hints"
            )
        self._read_at = now
        return self._hinted


class FeedbackService:
    """Validates feedback, assigns credit and stores it."""

    def __init__(
        self,
        logs: QueryLogRepository,
        feedback: FeedbackRepository,
        weights: WeightRepository,
        weight_cache: CachedWeightProvider | None = None,
    ) -> None:
        self._logs = logs
        self._feedback = feedback
        self._weights = weights
        self._weight_cache = weight_cache

    async def submit(self, submission: FeedbackSubmission) -> FeedbackResult:
        """Apply one piece of feedback; a second one for the same query replaces the first.

        Raises ``QueryNotFound`` for an unknown query id and ``InvalidFeedback`` (with every
        problem) when there is nothing to attribute the feedback to.
        """
        entry = await self._logs.get(submission.query_id)
        if entry is None:
            raise QueryNotFound(f"No query with id {submission.query_id}.")
        self._validate(submission, entry.in_scope, entry.domains)
        credit = credit_assignment(
            entry,
            submission.rating,
            submission.domains,
            [d.value for d in submission.missing_domains],
        )
        record = FeedbackRecord(
            query_id=submission.query_id,
            rating=submission.rating,
            domain_verdicts={v.domain: v.verdict for v in submission.domains},
            missing_domains=[d.value for d in submission.missing_domains],
            comment=submission.comment,
            credit=credit,
        )
        outcome = await self._feedback.record(record)
        if self._weight_cache is not None:
            self._weight_cache.invalidate()
        try:
            weights = await self._weights.get_all()
        except Exception:  # containment boundary: the feedback itself is already stored
            log_contained_failure(logger, "Reading the weights after feedback failed")
            weights = {}
        return FeedbackResult(status=outcome, weights=weights)

    @staticmethod
    def _validate(
        submission: FeedbackSubmission, in_scope: bool, domains: Mapping[str, DomainLog]
    ) -> None:
        if not in_scope or not domains:
            raise InvalidFeedback(
                "No agent answered this query, so there is nothing to give feedback on.",
                [{"field": "query_id", "message": "no agent answered"}],
            )
        problems: list[dict[str, str]] = []
        seen: set[str] = set()
        for index, verdict in enumerate(submission.domains):
            field = f"domains.{index}.domain"
            if verdict.domain not in domains:
                problems.append({"field": field, "message": "not part of the logged answer"})
            if verdict.domain in seen:
                problems.append({"field": field, "message": "given twice"})
            seen.add(verdict.domain)
        problems.extend(
            {"field": "missing_domains", "message": f"{domain.value} did answer"}
            for domain in submission.missing_domains
            if domain.value in domains and domains[domain.value].status == "answered"
        )
        if problems:
            raise InvalidFeedback("The feedback does not fit the logged answer.", problems)
