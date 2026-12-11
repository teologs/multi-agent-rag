"""Records of what the system did and what users said about it.

Plain Pydantic models shared by the query log, the feedback and learning code and the metrics
endpoint. They carry no behaviour that touches a database or a model.
"""

from collections.abc import Mapping
from datetime import datetime
from typing import Literal, NamedTuple, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Rating = Literal["up", "down"]
Verdict = Literal["good", "wrong", "incomplete"]
# What a user can mark on a down-rated answer. A source flag points at one numbered source; an
# overall flag is about the answer as a whole. What each flag does is data (see
# ``learning.LearningPolicy.flag_rules``), not part of this vocabulary.
FlagName = Literal["incorrect", "not_relevant", "missing_information", "did_not_answer"]
CITATION_FLAGS: frozenset[str] = frozenset({"incorrect", "not_relevant"})
# Names that earlier versions stored or accepted, and the flag they stand for today. A user
# cannot tell a wrong source from an outdated one, so both are ``incorrect``.
LEGACY_FLAG_NAMES: Mapping[str, FlagName] = {"wrong_or_outdated": "incorrect"}
NEUTRAL_WEIGHT = 1.0  # a domain or document nobody has judged is fully reliable
FeedbackOutcome = Literal["created", "updated"]
ConflictStatusText = Literal["ok", "skipped", "failed"]


def current_flag_name(value: object) -> object:
    """The flag name of today for a stored or submitted one (a legacy name is translated)."""
    return LEGACY_FLAG_NAMES.get(value, value) if isinstance(value, str) else value


def flag_spellings(flag: FlagName) -> list[str]:
    """Every name a stored row may use for ``flag``, the current one first (for SQL filters)."""
    return [flag, *sorted(old for old, new in LEGACY_FLAG_NAMES.items() if new == flag)]


class DocumentKey(NamedTuple):
    """One version of a document: what a learned document weight belongs to."""

    doc_id: str
    version: int

    def __str__(self) -> str:
        return f"{self.doc_id} v{self.version}"


class DocumentWeight(BaseModel):
    """The learned reliability of one document version."""

    doc_id: str
    version: int
    weight: float


class ReliabilityWeights(BaseModel):
    """What answering needs to know about learned trust: domain and document reliability.

    A domain or document version that is not listed is fully reliable (``NEUTRAL_WEIGHT``).
    """

    model_config = ConfigDict(frozen=True)

    domains: Mapping[str, float] = Field(default_factory=dict)
    documents: Mapping[DocumentKey, float] = Field(default_factory=dict)

    def domain(self, name: str) -> float:
        """The reliability of a domain."""
        return self.domains.get(name, NEUTRAL_WEIGHT)

    def document(self, doc_id: str, version: int) -> float:
        """The reliability of one document version."""
        return self.documents.get(DocumentKey(doc_id, version), NEUTRAL_WEIGHT)

    def distrusted(self) -> list[DocumentWeight]:
        """The documents below full reliability, in a stable order."""
        return [
            DocumentWeight(doc_id=key.doc_id, version=key.version, weight=weight)
            for key, weight in sorted(self.documents.items())
            if weight < NEUTRAL_WEIGHT
        ]


class DomainLog(BaseModel):
    """What one domain did for one query (only the fields worth keeping)."""

    status: str
    latency_ms: int | None = None
    confidence: float | None = None
    citations_used: int = 0
    error: str | None = None
    degraded: list[str] = Field(default_factory=list, description="Optional steps that fell back")
    secondary: bool = Field(False, description="Added by the routing guard, not the classifier")


def _unknown_tokens() -> dict[str, int | None]:
    return {"input": None, "output": None}


class LoggedCitation(BaseModel):
    """A numbered source of the answer: what a user's ``[marker]`` refers to."""

    marker: int
    chunk_id: str
    doc_id: str
    version: int
    domain: str


class QueryLogEntry(BaseModel):
    """One answered (or failed) request, as recorded in the query log."""

    query_id: str
    created_at: datetime | None = None
    query: str
    in_scope: bool = False
    classification_fallback: bool = False
    complexity: str | None = None
    domains: dict[str, DomainLog] = Field(default_factory=dict)
    citations: list[LoggedCitation] = Field(
        default_factory=list, description="The numbered sources of the answer"
    )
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


StepKind = Literal["domain", "document"]


class CreditStep(BaseModel):
    """One weight update: move a domain's or a document's weight towards ``target`` at ``rate``.

    A step of ``kind`` ``domain`` names the domain; one of ``kind`` ``document`` names the
    document version. Rows stored before document weights existed have neither a kind nor a
    document: they read as domain steps, so a correction still reverses them exactly.
    """

    model_config = ConfigDict(frozen=True)

    kind: StepKind = "domain"
    domain: str | None = None
    doc_id: str | None = None
    version: int | None = None
    target: float = Field(ge=0, le=1)
    rate: float = Field(gt=0, lt=1)

    @model_validator(mode="after")
    def _names_what_it_moves(self) -> Self:
        if self.kind == "domain" and self.domain is None:
            raise ValueError("a domain step names its domain")
        if self.kind == "document" and (self.doc_id is None or self.version is None):
            raise ValueError("a document step names its doc_id and version")
        return self

    @classmethod
    def for_document(cls, key: DocumentKey, target: float, rate: float) -> Self:
        """A step on the weight of one document version."""
        return cls(
            kind="document", doc_id=key.doc_id, version=key.version, target=target, rate=rate
        )

    @property
    def order(self) -> tuple[int, str, int]:
        """What the step moves, as a sort key: domain steps first, then documents by key.

        Applying steps in this order everywhere gives every transaction the same lock order.
        """
        if self.kind == "document":
            return (1, self.doc_id or "", self.version or 0)
        return (0, self.domain or "", 0)


class ResolvedFlag(BaseModel):
    """A flag tied to what the answer cited: the document a user flagged, and its domain."""

    flag: FlagName
    marker: int | None = None
    doc_id: str | None = None
    version: int | None = None
    domain: str | None = None

    _current_name = field_validator("flag", mode="before")(current_flag_name)

    @property
    def document(self) -> DocumentKey | None:
        """The flagged document version, when the flag points at a source."""
        if self.doc_id is None or self.version is None:
            return None
        return DocumentKey(self.doc_id, self.version)


class CreditResult(BaseModel):
    """What a piece of feedback does to the weights.

    The steps carry their own numbers and what they moved (a domain or one document version),
    so a corrected feedback can reverse exactly what was applied even if the policy has changed
    since. Rows stored by earlier versions have domain steps without a ``kind`` (they read as
    domain steps) and may carry routing keys (``bias``, ``memory``); those are ignored.
    """

    steps: list[CreditStep] = Field(default_factory=list)


class NegativeFeedback(BaseModel):
    """A thumbs-down as stored, with what the offline review reads of it."""

    model_config = ConfigDict(frozen=True)

    query_id: str
    comment: str | None = None
    flags: tuple[ResolvedFlag, ...] = ()
    updated_at: datetime | None = None


class WeightChange(BaseModel):
    """One weight the offline review changes: the steps to apply and what justifies them."""

    model_config = ConfigDict(frozen=True)

    steps: tuple[CreditStep, ...] = Field(min_length=1, description="One step per agreeing report")
    evidence: int = Field(ge=1, description="Independent feedback items that agree")
    query_ids: tuple[str, ...] = Field(description="The feedback items the change rests on")
    note: str = Field(description="Why the change was applied, kept in the audit trail")


class FeedbackRecord(BaseModel):
    """Feedback as stored: the user's input plus the credit it was turned into."""

    query_id: str
    rating: Rating
    domain_verdicts: dict[str, Verdict] = Field(default_factory=dict)
    flags: list[ResolvedFlag] = Field(default_factory=list)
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
    added_by_guard: int = Field(0, description="Runs in which the routing guard added the domain")


class FlaggedDocument(BaseModel):
    """A document users flagged on a down-rated answer, for a human to review."""

    doc_id: str
    version: int
    domain: str
    incorrect: int = Field(0, description="Answers where it was flagged incorrect")
    not_relevant: int = Field(0, description="Answers where it was flagged not relevant")


class FeedbackComment(BaseModel):
    """A comment a user left with a rating, shown next to the question it was about."""

    query_id: str
    rating: Rating
    query: str
    comment: str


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
    flagged_documents: list[FlaggedDocument] = Field(
        default_factory=list, description="Documents flagged most often by users, for review"
    )
    document_weights: list[DocumentWeight] = Field(
        default_factory=list,
        description="Documents the system now trusts less (learned weight below 1.0)",
    )
    comments: list[FeedbackComment] = Field(
        default_factory=list,
        description="The latest user comments: stored for a human, they change nothing",
    )
