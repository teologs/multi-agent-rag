"""Confidence scoring: pure functions from measured signals to a score and a level.

The score is never the model's opinion of itself. It is computed from three measurements of
one domain's answer, then adjusted by the domain's reliability weight and two penalties::

    R  retrieval strength   (best similarity, rescaled between two calibrated bounds)
    E  evidence             (relevant chunks found, 2 or more is enough)
    C  citation coverage    (share of claims that cite a verified source)

    score = (0.4 R + 0.3 E + 0.3 C) x weight - 0.1 [a retry was needed] - 0.2 [unresolved conflict]

Levels: ``high`` at or above ``high``, ``medium`` at or above ``low``, otherwise ``low``. The
overall level is the weakest level among the domains that answered or found nothing: one weak
part must not hide behind a strong one. A domain that failed (error, timeout, unavailable) is
not a knowledge gap: it does not lower the score, but it caps the overall level at medium
because part of the question could not be checked.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from rag_system.errors import ConfigurationError
from rag_system.schemas import (
    AnswerStatus,
    ConflictResolution,
    DomainAnswer,
    DomainConfidenceOut,
    Level,
)

W_RETRIEVAL = 0.4
W_EVIDENCE = 0.3
W_COVERAGE = 0.3
RETRY_PENALTY = 0.1
CONFLICT_PENALTY = 0.2
EVIDENCE_ENOUGH = 2  # relevant chunks that count as full evidence
WEAK_RETRIEVAL = 0.5  # below this retrieval strength the reasons mention it
LEVEL_RANK: dict[Level, int] = {"low": 0, "medium": 1, "high": 2}
_FAILED: frozenset[AnswerStatus] = frozenset({"error", "timeout", "unavailable"})
_STATUS_REASON: dict[AnswerStatus, str] = {
    "no_evidence": "no relevant documents were found",
    "error": "the agent failed",
    "timeout": "the agent took too long",
    "unavailable": "this knowledge base is not available",
    "answered": "",
}


@dataclass(frozen=True)
class ConfidenceThresholds:
    """Level boundaries on the score and the similarity range that maps to retrieval strength."""

    high: float
    low: float
    sim_low: float
    sim_high: float

    def __post_init__(self) -> None:
        """Reject boundaries that cannot be ordered (a startup error, not a runtime surprise)."""
        if not 0 <= self.low < self.high <= 1:
            raise ConfigurationError(
                f"Confidence thresholds need 0 <= low < high <= 1, got low={self.low}, "
                f"high={self.high}"
            )
        if not self.sim_low < self.sim_high:
            raise ConfigurationError(
                f"Similarity bounds need sim_low < sim_high, got {self.sim_low} and {self.sim_high}"
            )


class DomainConfidence(BaseModel):
    """The confidence of one domain, with its normalised components for debugging."""

    domain: str
    status: AnswerStatus
    sub_query: str = ""
    score: float
    level: Level
    reasons: list[str] = Field(default_factory=list)
    components: dict[str, float] = Field(default_factory=dict)

    def out(self) -> DomainConfidenceOut:
        """The public form (without the components)."""
        return DomainConfidenceOut(score=self.score, level=self.level, reasons=self.reasons)


@dataclass(frozen=True)
class ConfidenceAssessment:
    """Per-domain confidence and the overall result."""

    per_domain: dict[str, DomainConfidence]
    score: float | None
    level: Level | None
    capped_by_failure: bool = False
    unresolved_domains: frozenset[str] = field(default_factory=frozenset)


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    """``value`` limited to ``low..high``."""
    return max(low, min(high, value))


def level_for(score: float, t: ConfidenceThresholds) -> Level:
    """The level of a score."""
    if score >= t.high:
        return "high"
    return "medium" if score >= t.low else "low"


def retrieval_strength(similarity: float | None, t: ConfidenceThresholds) -> float:
    """Rescale a cosine similarity between the calibrated bounds into ``0..1``."""
    if similarity is None:
        return 0.0
    return clamp((similarity - t.sim_low) / (t.sim_high - t.sim_low))


def best_similarity(answer: DomainAnswer) -> float | None:
    """The best similarity of the relevant chunks, else of all retrieved chunks, else None."""
    signals = answer.signals
    if signals.top_dense_similarity is not None:
        return signals.top_dense_similarity
    return signals.top_retrieved_similarity


def domain_confidence(
    answer: DomainAnswer,
    *,
    unresolved_conflict: bool,
    weight: float,
    t: ConfidenceThresholds,
) -> DomainConfidence:
    """Score one domain's answer. Anything but ``answered`` scores 0 and ``low``."""
    base = {"domain": answer.domain, "status": answer.status, "sub_query": answer.sub_query}
    if answer.status != "answered":
        return DomainConfidence(
            **base, score=0.0, level="low", reasons=[_STATUS_REASON[answer.status]]
        )
    similarity = best_similarity(answer)
    retrieval = retrieval_strength(similarity, t)
    evidence = min(answer.signals.relevant / EVIDENCE_ENOUGH, 1.0)
    coverage = clamp(answer.signals.citation_coverage)
    retried = answer.signals.attempts > 1
    raw = W_RETRIEVAL * retrieval + W_EVIDENCE * evidence + W_COVERAGE * coverage
    score = clamp(raw * weight - RETRY_PENALTY * retried - CONFLICT_PENALTY * unresolved_conflict)
    reasons: list[str] = []
    if similarity is None:
        reasons.append("no similarity was measured")
    elif retrieval < WEAK_RETRIEVAL:
        reasons.append(f"weak retrieval ({similarity:.2f})")
    if evidence < 1.0:
        reasons.append(f"only {answer.signals.relevant} relevant chunk(s)")
    uncited = sum(1 for claim in answer.claims if not claim.citations)
    if uncited:
        reasons.append(f"{uncited} of {len(answer.claims)} claims uncited")
    if retried:
        reasons.append("retry was needed")
    if unresolved_conflict:
        reasons.append("unresolved conflict between sources")
    if weight < 1.0:
        reasons.append(f"reliability weight {weight:.2f}")
    return DomainConfidence(
        **base,
        score=round(score, 4),
        level=level_for(score, t),
        reasons=reasons,
        components={
            "retrieval": round(retrieval, 4),
            "evidence": round(evidence, 4),
            "coverage": round(coverage, 4),
            "weight": weight,
        },
    )


def overall_confidence(
    per_domain: Mapping[str, DomainConfidence], t: ConfidenceThresholds
) -> tuple[float | None, Level | None, bool]:
    """Overall ``(score, level, capped_by_failure)`` from the per-domain results.

    The weakest domain among those that answered or found nothing decides. Failed domains cap
    the level at medium. Without any needed domain the result is ``(None, None, False)``; when
    every needed domain failed there is nothing to judge and the result is low with score 0.
    """
    if not per_domain:
        return None, None, False
    counted = [c for c in per_domain.values() if c.status not in _FAILED]
    failed = len(counted) < len(per_domain)
    if not counted:
        return 0.0, "low", True
    score = min(c.score for c in counted)
    level = min((level_for(c.score, t) for c in counted), key=LEVEL_RANK.__getitem__)
    if failed and LEVEL_RANK[level] > LEVEL_RANK["medium"]:
        level = "medium"
    return score, level, failed


def unresolved_domains(resolutions: Sequence[ConflictResolution]) -> frozenset[str]:
    """The domains that take part in a conflict nobody could settle."""
    return frozenset(d for r in resolutions if not r.resolved for d in r.domains)


def assess_confidence(
    answers: Sequence[DomainAnswer],
    resolutions: Sequence[ConflictResolution],
    weights: Mapping[str, float],
    t: ConfidenceThresholds,
) -> ConfidenceAssessment:
    """Confidence of every domain and of the whole answer (pure)."""
    unresolved = unresolved_domains(resolutions)
    per_domain = {
        a.domain: domain_confidence(
            a,
            unresolved_conflict=a.domain in unresolved,
            weight=weights.get(a.domain, 1.0),
            t=t,
        )
        for a in sorted(answers, key=lambda a: a.domain)
    }
    score, level, capped = overall_confidence(per_domain, t)
    return ConfidenceAssessment(per_domain, score, level, capped, unresolved)
