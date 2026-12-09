"""Records of what the system did and what users said about it.

Plain Pydantic models shared by the query log, the feedback and learning code and the metrics
endpoint. They carry no behaviour that touches a database or a model.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

Rating = Literal["up", "down"]
Verdict = Literal["good", "wrong", "incomplete"]
FeedbackOutcome = Literal["created", "updated"]
ConflictStatusText = Literal["ok", "skipped", "failed"]


class DomainLog(BaseModel):
    """What one domain did for one query (only the fields worth keeping)."""

    status: str
    latency_ms: int | None = None
    confidence: float | None = None
    citations_used: int = 0
    error: str | None = None
    degraded: list[str] = Field(default_factory=list, description="Optional steps that fell back")


def _unknown_tokens() -> dict[str, int | None]:
    return {"input": None, "output": None}


class QueryLogEntry(BaseModel):
    """One answered (or failed) request, as recorded in the query log."""

    query_id: str
    created_at: datetime | None = None
    query: str
    in_scope: bool = False
    classification_fallback: bool = False
    complexity: str | None = None
    domains: dict[str, DomainLog] = Field(default_factory=dict)
    confidence_level: str | None = None
    conflict_status: ConflictStatusText | None = None
    total_ms: int = 0
    models: dict[str, int] = Field(default_factory=dict, description="model name -> LLM calls")
    fallback_calls: int = Field(0, description="LLM calls a fallback model answered")
    tokens: dict[str, int | None] = Field(
        default_factory=_unknown_tokens,
        description="None when no call reported its usage",
    )
    preset: str | None = None
    http_status: int = 200

    def contributing(self) -> dict[str, int]:
        """The domains that contributed to the answer, with their ``citations_used``."""
        return {d: log.citations_used for d, log in self.domains.items() if log.citations_used > 0}


class DomainVerdict(BaseModel):
    """An explicit judgement of one domain's part of an answer."""

    domain: str
    verdict: Verdict


class CreditStep(BaseModel):
    """One weight update: move a domain's weight towards ``target`` at ``rate``."""

    domain: str
    target: float = Field(ge=0, le=1)
    rate: float = Field(gt=0, lt=1)


class CreditResult(BaseModel):
    """What a piece of feedback does to the weights and to the routing bias."""

    steps: list[CreditStep] = Field(default_factory=list)
    missing_domains: list[str] = Field(default_factory=list)


class FeedbackRecord(BaseModel):
    """Feedback as stored: the user's input plus the credit it was turned into."""

    query_id: str
    rating: Rating
    domain_verdicts: dict[str, Verdict] = Field(default_factory=dict)
    missing_domains: list[str] = Field(default_factory=list)
    comment: str | None = None
    credit: CreditResult = Field(default_factory=CreditResult)


class DomainMetrics(BaseModel):
    """Performance of one domain over the selected period."""

    routed: int = 0
    answered_rate: float = 0.0
    no_evidence_rate: float = 0.0
    error_rate: float = 0.0
    timeout_rate: float = 0.0
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
    average_confidence: float = 0.0
    escalation_rate: float = 0.0
    feedback_up: int = 0
    feedback_down: int = 0
    weight: float = 1.0


class ConflictDetectorMetrics(BaseModel):
    """How often conflict detection ran, was skipped or failed."""

    runs: int = 0
    skipped: int = 0
    failed: int = 0


class MetricsReport(BaseModel):
    """``GET /metrics``: overall and per-agent numbers computed from the query log."""

    since: str
    queries: int = 0
    in_scope_rate: float = 0.0
    answered_rate: float = Field(
        0.0, description="Share of in-scope queries with an answered domain"
    )
    classification_fallback_rate: float = 0.0
    latency_p50_ms: float = 0.0
    latency_p95_ms: float = 0.0
    http_503: int = 0
    http_504: int = 0
    fallback_model_rate: float = Field(
        0.0, description="Share of queries where a fallback model answered at least one LLM call"
    )
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    domains: dict[str, DomainMetrics] = Field(default_factory=dict)
    conflict_detector: ConflictDetectorMetrics = Field(default_factory=ConflictDetectorMetrics)
