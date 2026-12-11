"""Feedback: validation, credit assignment, and the cached reader of what it taught.

Users see the numbered sources of an answer, not the agents behind them. A user rates the
answer and, on a thumbs-down, may flag a source (``incorrect`` or ``not_relevant``, by its
marker) or the answer as a whole (``missing_information``, ``did_not_answer``). The service maps
each marker to the chunk, document and domain recorded in the query log, so no user ever names
a domain.

What feedback changes is *trust*, and only as far as a click can know: ``incorrect`` lowers the
learned weight of the document the marker points at. Everything else a user says is recorded
with the comment and counted in the metrics; the offline review (``review``) reads it together
with the logged trace and is what may move a domain's reliability. Feedback never changes
routing: a domain the classifier missed is added by the routing guard at answer time
(``routing_guard``). Which flag does what is data (``learning.LearningPolicy.flag_rules``).

``FeedbackService.submit`` is the one write path: it validates the feedback against the logged
query, turns it into credit (``learning.credit_assignment``) and hands everything to the
repository, which applies it in one transaction. The field ``domains`` (verdicts) names domains
directly: that is the expert path for administrators and tests. ``CachedWeightProvider`` is the
read side used while answering: it re-reads the database at most every ``ttl_s`` seconds and, if
a read fails, keeps the last known values (or none), so learning can never fail a query.

The old flag name ``wrong_or_outdated`` is still accepted and means ``incorrect``.
"""

import logging
import time
from collections.abc import Callable, Sequence
from typing import Annotated, Self

from pydantic import (
    BaseModel,
    Field,
    StringConstraints,
    ValidationInfo,
    field_validator,
    model_validator,
)

from rag_system.errors import InvalidFeedback, QueryNotFound
from rag_system.learning import DEFAULT_POLICY, LearningPolicy, credit_assignment
from rag_system.log_store import (
    FeedbackRepository,
    QueryLogRepository,
    WeightReader,
    WeightRepository,
)
from rag_system.records import (
    CITATION_FLAGS,
    DocumentWeight,
    DomainVerdict,
    FeedbackOutcome,
    FeedbackRecord,
    FlagName,
    QueryLogEntry,
    Rating,
    ReliabilityWeights,
    ResolvedFlag,
    current_flag_name,
)
from rag_system.utils import log_contained_failure

logger = logging.getLogger(__name__)

MAX_COMMENT_CHARS = 1000


class FeedbackFlag(BaseModel):
    """One thing a user marked on a down-rated answer.

    ``incorrect`` and ``not_relevant`` are about one numbered source and need its ``marker``;
    ``missing_information`` and ``did_not_answer`` are about the whole answer and take no
    marker. ``wrong_or_outdated`` (the name of ``incorrect`` in earlier versions) is read as
    ``incorrect``.
    """

    flag: FlagName
    marker: int | None = Field(
        None, ge=1, description="The [number] of the source in the answer; source flags only"
    )

    _current_name = field_validator("flag", mode="before")(current_flag_name)

    @model_validator(mode="after")
    def _marker_only_for_source_flags(self) -> Self:
        if self.flag in CITATION_FLAGS and self.marker is None:
            raise ValueError(f"{self.flag} is about a source: give its marker")
        if self.flag not in CITATION_FLAGS and self.marker is not None:
            raise ValueError(f"{self.flag} is about the whole answer: leave the marker out")
        return self


class FeedbackSubmission(BaseModel):
    """What a user sends about one answer."""

    query_id: str
    rating: Rating
    flags: list[FeedbackFlag] = Field(
        default_factory=list,
        description="What was wrong; only with a down rating. Sources are flagged by marker.",
    )
    comment: Annotated[str, StringConstraints(max_length=MAX_COMMENT_CHARS)] | None = Field(
        None, description="Free text, kept for a human; it has no automatic effect"
    )
    domains: list[DomainVerdict] = Field(
        default_factory=list,
        description="Expert path: a verdict per domain, named directly (administrators, tests)",
    )

    @field_validator("flags")
    @classmethod
    def _flags_need_a_down_rating(
        cls, flags: list[FeedbackFlag], info: ValidationInfo
    ) -> list[FeedbackFlag]:
        if flags and info.data.get("rating") == "up":
            raise ValueError("flags can only be given with a down rating")
        return flags


class FeedbackResult(BaseModel):
    """What the API returns: whether the feedback is new and the weights after it."""

    status: FeedbackOutcome
    weights: dict[str, float] = Field(description="The reliability weight of every domain")
    document_weights: list[DocumentWeight] = Field(
        default_factory=list, description="The documents now trusted less (weight below 1.0)"
    )


class CachedWeightProvider:
    """Reliability weights from the database, re-read at most every ``ttl_s`` seconds.

    A failed read keeps the last known weights, or full reliability for every domain and
    document when there are none.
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
        self._weights = ReliabilityWeights()
        self._read_at: float | None = None

    def invalidate(self) -> None:
        """Make the next call read the database (after this process changed the weights)."""
        self._read_at = None

    async def weights(self) -> ReliabilityWeights:
        """The current weights; never raises."""
        now = self._clock()
        if self._read_at is not None and now - self._read_at < self._ttl_s:
            return self._weights
        try:
            self._weights = ReliabilityWeights(
                domains=await self._repository.get_all(),
                documents=await self._repository.get_documents(),
            )
        except Exception:  # containment boundary: weights only refine the scores
            log_contained_failure(
                logger, "Reading the reliability weights failed; keeping the last known"
            )
        self._read_at = now  # also after a failure, so a down database is not hammered
        return self._weights


class FeedbackService:
    """Validates feedback, assigns credit and stores it."""

    def __init__(
        self,
        logs: QueryLogRepository,
        feedback: FeedbackRepository,
        weights: WeightRepository,
        weight_cache: CachedWeightProvider | None = None,
        *,
        policy: LearningPolicy = DEFAULT_POLICY,
    ) -> None:
        """``weight_cache`` is told to re-read the weights after every feedback."""
        self._logs = logs
        self._feedback = feedback
        self._weights = weights
        self._weight_cache = weight_cache
        self._policy = policy

    async def submit(self, submission: FeedbackSubmission) -> FeedbackResult:
        """Apply one piece of feedback; a second one for the same query replaces the first.

        Raises ``QueryNotFound`` for an unknown query id and ``InvalidFeedback`` (with every
        problem) when there is nothing to attribute the feedback to or a flag points at a
        source the answer does not have.
        """
        entry = await self._logs.get(submission.query_id)
        if entry is None:
            raise QueryNotFound(f"No query with id {submission.query_id}.")
        self._validate(submission, entry)
        flags = self._resolve(submission.flags, entry)
        credit = credit_assignment(
            entry, submission.rating, submission.domains, flags=flags, policy=self._policy
        )
        record = FeedbackRecord(
            query_id=submission.query_id,
            rating=submission.rating,
            domain_verdicts={v.domain: v.verdict for v in submission.domains},
            flags=flags,
            comment=submission.comment,
            credit=credit,
        )
        outcome = await self._feedback.record(record)
        if self._weight_cache is not None:
            self._weight_cache.invalidate()
        try:
            weights = await self._weights.get_all()
            distrusted = ReliabilityWeights(documents=await self._weights.get_documents())
        except Exception:  # containment boundary: the feedback itself is already stored
            log_contained_failure(logger, "Reading the weights after feedback failed")
            return FeedbackResult(status=outcome, weights={})
        return FeedbackResult(
            status=outcome, weights=weights, document_weights=distrusted.distrusted()
        )

    @staticmethod
    def _resolve(flags: Sequence[FeedbackFlag], entry: QueryLogEntry) -> list[ResolvedFlag]:
        """Tie every flag to the document and domain its marker stands for (validated already)."""
        sources = {c.marker: c for c in entry.citations}
        resolved = []
        for flag in flags:
            source = sources.get(flag.marker) if flag.marker is not None else None
            resolved.append(
                ResolvedFlag(
                    flag=flag.flag,
                    marker=flag.marker,
                    doc_id=source.doc_id if source else None,
                    version=source.version if source else None,
                    domain=source.domain if source else None,
                )
            )
        return resolved

    @staticmethod
    def _validate(submission: FeedbackSubmission, entry: QueryLogEntry) -> None:
        domains = entry.domains
        if not entry.in_scope or not domains:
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
        problems.extend(FeedbackService._flag_problems(submission.flags, entry))
        if problems:
            raise InvalidFeedback("The feedback does not fit the logged answer.", problems)

    @staticmethod
    def _flag_problems(flags: Sequence[FeedbackFlag], entry: QueryLogEntry) -> list[dict[str, str]]:
        markers = sorted(c.marker for c in entry.citations)
        available = ", ".join(f"[{m}]" for m in markers) or "none"
        problems: list[dict[str, str]] = []
        seen: set[tuple[str, int | None]] = set()
        for index, flag in enumerate(flags):
            if flag.marker is not None and flag.marker not in markers:
                problems.append(
                    {
                        "field": f"flags.{index}.marker",
                        "message": f"the answer has no source [{flag.marker}] (its sources: "
                        f"{available})",
                    }
                )
            if (flag.flag, flag.marker) in seen:
                problems.append({"field": f"flags.{index}", "message": "given twice"})
            seen.add((flag.flag, flag.marker))
        return problems
