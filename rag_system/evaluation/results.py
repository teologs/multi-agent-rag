"""What one run of one question leaves behind: a compact record, built from the response.

The record keeps what the metrics need and nothing else (not the whole response), so a run
directory stays small and a metric can be added later and computed from the records alone.
"""

from typing import Literal

from pydantic import BaseModel, Field

from rag_system.schemas import Level, QueryResponse, TraceHit
from rag_system.usage import ModelTokens

FactStatus = Literal["present", "partial", "missing", "contradicted"]
FACT_WEIGHT: dict[str, float] = {
    "present": 1.0,
    "partial": 0.5,
    "missing": 0.0,
    "contradicted": 0.0,
}


class DomainOutcome(BaseModel):
    """One domain agent's result."""

    domain: str
    status: str
    level: Level | None = None
    score: float | None = None
    citations_used: int = 0
    retrieved: list[TraceHit] = Field(default_factory=list)
    relevant_ids: list[str] = Field(default_factory=list)


class CitationInfo(BaseModel):
    """A citation of the final answer."""

    marker: int
    chunk_id: str
    doc_id: str
    domain: str
    snippet: str = ""


class ConflictInfo(BaseModel):
    """A conflict the system reported, with the documents on each side."""

    resolved: bool
    winner_doc_ids: list[str] = Field(default_factory=list)
    other_doc_ids: list[str] = Field(default_factory=list)


class RunUsage(BaseModel):
    """Calls and tokens of one run, per model."""

    calls: int = 0
    fallback_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    by_model: dict[str, ModelTokens] = Field(default_factory=dict)
    calls_by_model: dict[str, int] = Field(default_factory=dict)


class SentenceVerdict(BaseModel):
    """The judge's verdict on one sentence of the answer."""

    text: str
    markers: list[int]
    supported: bool


class JudgeResult(BaseModel):
    """The judge's grading of one answer. ``facts`` are in the order of the item's key facts."""

    facts: list[FactStatus]
    sentences: list[SentenceVerdict] = Field(default_factory=list)
    follows_winner: bool | None = None  # conflict items: the answer gives the winning version
    model: str = ""


class RunRecord(BaseModel):
    """One question run once (``rep`` counts the repeats)."""

    item_id: str
    rep: int = 0
    error: str | None = None  # set when the run failed; every other field is then empty
    in_scope: bool = True
    routed: list[str] = Field(default_factory=list)
    classification_fallback: bool = False
    domains: list[DomainOutcome] = Field(default_factory=list)
    answer: str = ""
    citations: list[CitationInfo] = Field(default_factory=list)
    removed_markers: int = 0
    uncited_sentences: int = 0
    conflicts: list[ConflictInfo] = Field(default_factory=list)
    escalation_required: bool = False
    confidence_level: Level | None = None
    latency_ms: int = 0
    usage: RunUsage = Field(default_factory=RunUsage)
    judge: JudgeResult | None = None
    judge_error: str | None = None


def is_broken(record: RunRecord) -> bool:
    """True when the run never reached a model: the classifier fell back, or no call finished.

    The system contains a provider failure (no credit, an outage) and still answers, so such a
    run is not an error record; this is how it is told apart from a poor answer.
    """
    return record.error is None and (record.classification_fallback or record.usage.calls == 0)


def error_record(item_id: str, rep: int, error: str, latency_ms: int = 0) -> RunRecord:
    """The record of a run that raised or timed out."""
    return RunRecord(item_id=item_id, rep=rep, error=error[:300], latency_ms=latency_ms)


def record_from_response(item_id: str, rep: int, response: QueryResponse) -> RunRecord:
    """The record of a finished run; ``response`` must have been made with ``debug=True``."""
    debug = response.debug or {}
    traces = debug.get("traces", {})
    usage = debug.get("usage", {})
    doc_of = {c.marker: c.doc_id for c in response.citations}
    # the cited chunks' text, longer than the citation snippet, so a claim can be checked
    texts = {
        h["chunk_id"]: h.get("content", "") for t in traces.values() for h in t.get("retrieved", [])
    }
    outcomes = []
    for d in response.domains:
        confidence = response.confidence.per_domain.get(d.domain)
        trace = traces.get(d.domain, {})
        outcomes.append(
            DomainOutcome(
                domain=d.domain,
                status=d.status,
                level=confidence.level if confidence else None,
                score=confidence.score if confidence else None,
                citations_used=d.citations_used,
                retrieved=[
                    TraceHit.model_validate({**h, "content": ""})
                    for h in trace.get("retrieved", [])
                ],
                relevant_ids=trace.get("relevant_ids", []),
            )
        )
    calls_by_model = dict(usage.get("models", {}))
    return RunRecord(
        item_id=item_id,
        rep=rep,
        in_scope=response.in_scope,
        routed=sorted(d.domain for d in response.domains),
        classification_fallback=response.classification_fallback,
        domains=outcomes,
        answer=response.answer,
        citations=[
            CitationInfo(
                marker=c.marker,
                chunk_id=c.chunk_id,
                doc_id=c.doc_id,
                domain=c.domain,
                snippet=texts.get(c.chunk_id) or c.snippet,
            )
            for c in response.citations
        ],
        removed_markers=len(debug.get("removed_markers", [])),
        uncited_sentences=int(debug.get("uncited_sentences", 0)),
        conflicts=[
            ConflictInfo(
                resolved=c.resolved,
                winner_doc_ids=sorted({doc_of[m] for m in c.winner_markers if m in doc_of}),
                other_doc_ids=sorted({doc_of[m] for m in c.other_markers if m in doc_of}),
            )
            for c in response.conflicts
        ],
        escalation_required=response.escalation.required,
        confidence_level=response.confidence.level,
        latency_ms=response.total_ms,
        usage=RunUsage(
            calls=sum(calls_by_model.values()),
            fallback_calls=int(usage.get("fallback_calls", 0)),
            input_tokens=int(usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
            reasoning_tokens=int(usage.get("reasoning_tokens") or 0),
            by_model={
                k: ModelTokens.model_validate(v) for k, v in usage.get("by_model", {}).items()
            },
            calls_by_model=calls_by_model,
        ),
    )
