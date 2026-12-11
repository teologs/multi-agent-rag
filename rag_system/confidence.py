"""Confidence scoring: pure functions from measured signals to a score and a level.

The score is never the model's opinion of itself. It is computed from three measurements of
one domain's answer, then adjusted by learned reliability and two penalties::

    R  retrieval strength   (best similarity, rescaled between two calibrated bounds)
    E  evidence             (relevant chunks found, 2 or more is enough)
    C  citation coverage    (share of claims that cite a verified source)

    score = (0.4 R + 0.3 E + 0.3 C) x weight x document x discount
            - 0.1 [a retry was needed] - 0.2 [unresolved conflict]

``weight`` is the learned reliability of the domain. ``document`` is the lowest learned weight
among the document versions the domain cited in its answer: one distrusted source is enough to
lower the confidence of the answer that leans on it, and a reason names it. A document nobody
flagged counts 1.0.

``discount`` is 1.0, except for a domain the routing guard added (the classifier did not choose
it): its score is multiplied by the policy's ``secondary_weight`` (0.8), so an answer nobody
asked for outright is trusted less.

Levels: ``high`` at or above ``high``, ``medium`` at or above ``low``, otherwise ``low``.

The answering model also states how far its sources support its answer (``full``, ``partial``,
``none``). That judgement is a category, not a measurement, so it is never averaged into the
score: it can only cap the level (``partial`` at medium, ``none`` at low) after the score has
decided it. A model's confidence in itself is poorly calibrated and tends to be highest when it
is wrong; the measured signals are not. Its view is already partly in E (the grader's verdict
decides which chunks count), so it may lower the level and never raise it.

The overall is the weakest level among the domains that answered or found nothing: one weak
part must not hide behind a strong one. A domain that failed (error, timeout, unavailable) is
not a knowledge gap: it does not lower the score, but it caps the overall level at medium
because part of the question could not be checked.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from rag_system.errors import ConfigurationError
from rag_system.records import NEUTRAL_WEIGHT, DocumentKey
from rag_system.schemas import (
    AnswerStatus,
    ConflictResolution,
    DomainAnswer,
    DomainConfidenceOut,
    Level,
    Support,
)

W_RETRIEVAL = 0.4
W_EVIDENCE = 0.3
W_COVERAGE = 0.3
RETRY_PENALTY = 0.1
CONFLICT_PENALTY = 0.2
EVIDENCE_ENOUGH = 2  # relevant chunks that count as full evidence
WEAK_RETRIEVAL = 0.5  # below this retrieval strength the reasons mention it
LEVEL_RANK: dict[Level, int] = {"low": 0, "medium": 1, "high": 2}
# The highest level each self-assessment allows ("full" allows everything).
SUPPORT_CAP: dict[Support, Level] = {"full": "high", "partial": "medium", "none": "low"}
_CAP_REASON: dict[Support, str] = {
    "full": "",
    "partial": "capped at medium: the agent judged its answer partly supported",
    "none": "capped at low: the agent judged that its sources do not answer the question",
}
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
    self_assessment: Support | None = Field(
        default=None, description="The agent's own judgement; None unless the domain answered"
    )
    capped: bool = Field(
        default=False, description="The self-assessment lowered the level below the score's"
    )

    def out(self) -> DomainConfidenceOut:
        """The public form (without the components)."""
        return DomainConfidenceOut(
            score=self.score,
            level=self.level,
            reasons=self.reasons,
            self_assessment=self.self_assessment,
            capped=self.capped,
        )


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


def cap_level(level: Level, support: Support) -> Level:
    """``level``, lowered to what ``support`` allows; never raised."""
    return min(level, SUPPORT_CAP[support], key=LEVEL_RANK.__getitem__)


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


def least_reliable_document(
    answer: DomainAnswer, document_weights: Mapping[DocumentKey, float]
) -> tuple[DocumentKey, float] | None:
    """The document version the answer cites that has the lowest weight, with that weight.

    None when the answer cites nothing. Equal weights are ordered by document, so the result
    never depends on the order of the claims.
    """
    cited = {DocumentKey(c.doc_id, c.version) for claim in answer.claims for c in claim.citations}
    weights = [(key, document_weights.get(key, NEUTRAL_WEIGHT)) for key in sorted(cited)]
    return min(weights, key=lambda item: item[1], default=None)


def domain_confidence(  # noqa: PLR0913 - the answer, the factors that scale it and the thresholds
    answer: DomainAnswer,
    *,
    unresolved_conflict: bool,
    weight: float,
    t: ConfidenceThresholds,
    discount: float = 1.0,
    document_weights: Mapping[DocumentKey, float] | None = None,
) -> DomainConfidence:
    """Score one domain's answer. Anything but ``answered`` scores 0 and ``low``.

    ``discount`` multiplies the score of a secondary domain and ``document_weights`` holds the
    learned weights of documents (see the module docstring).
    """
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
    weakest = least_reliable_document(answer, document_weights or {})
    document = weakest[1] if weakest else NEUTRAL_WEIGHT
    score = clamp(
        raw * weight * document * discount
        - RETRY_PENALTY * retried
        - CONFLICT_PENALTY * unresolved_conflict
    )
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
    if weakest and document < NEUTRAL_WEIGHT:
        reasons.append(f"document {weakest[0]} weight {document:.2f}")
    if discount < 1.0:
        reasons.append(f"secondary domain (added by the routing guard): score x {discount:.2f}")
    support = answer.signals.self_assessment
    scored = level_for(score, t)
    level = cap_level(scored, support)
    capped = level != scored
    if capped:
        reasons.append(_CAP_REASON[support])
    return DomainConfidence(
        **base,
        score=round(score, 4),
        level=level,
        reasons=reasons,
        self_assessment=support,
        capped=capped,
        components={
            "retrieval": round(retrieval, 4),
            "evidence": round(evidence, 4),
            "coverage": round(coverage, 4),
            "weight": weight,
            "document": document,
            "discount": discount,
        },
    )


def overall_confidence(
    per_domain: Mapping[str, DomainConfidence],
) -> tuple[float | None, Level | None, bool]:
    """Overall ``(score, level, capped_by_failure)`` from the per-domain results.

    The weakest domain among those that answered or found nothing decides, by the level it
    ended with (a self-assessment cap included), so a capped domain lowers the overall level
    while the overall score stays the lowest measured score. Failed domains cap the level at
    medium. Without any needed domain the result is ``(None, None, False)``; when
    every needed domain failed there is nothing to judge and the result is low with score 0.
    """
    if not per_domain:
        return None, None, False
    counted = [c for c in per_domain.values() if c.status not in _FAILED]
    failed = len(counted) < len(per_domain)
    if not counted:
        return 0.0, "low", True
    score = min(c.score for c in counted)
    level = min((c.level for c in counted), key=LEVEL_RANK.__getitem__)
    if failed and LEVEL_RANK[level] > LEVEL_RANK["medium"]:
        level = "medium"
    return score, level, failed


def unresolved_domains(resolutions: Sequence[ConflictResolution]) -> frozenset[str]:
    """The domains that take part in a conflict nobody could settle."""
    return frozenset(d for r in resolutions if not r.resolved for d in r.domains)


def assess_confidence(  # noqa: PLR0913 - the answers, what they are scaled by and the thresholds
    answers: Sequence[DomainAnswer],
    resolutions: Sequence[ConflictResolution],
    weights: Mapping[str, float],
    t: ConfidenceThresholds,
    discounts: Mapping[str, float] | None = None,
    *,
    document_weights: Mapping[DocumentKey, float] | None = None,
) -> ConfidenceAssessment:
    """Confidence of every domain and of the whole answer (pure).

    ``discounts`` maps a secondary domain to the factor on its score; a domain not listed has 1.0.
    ``document_weights`` are the learned weights of document versions; one not listed has 1.0.
    """
    unresolved = unresolved_domains(resolutions)
    per_domain = {
        a.domain: domain_confidence(
            a,
            unresolved_conflict=a.domain in unresolved,
            weight=weights.get(a.domain, 1.0),
            t=t,
            discount=(discounts or {}).get(a.domain, 1.0),
            document_weights=document_weights,
        )
        for a in sorted(answers, key=lambda a: a.domain)
    }
    score, level, capped = overall_confidence(per_domain)
    return ConfidenceAssessment(per_domain, score, level, capped, unresolved)
