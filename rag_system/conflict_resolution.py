"""Conflict resolution: deterministic code decides which side of a conflict to prefer.

For each conflict the detector found, every side (the claims resting on one source) gets a
score from its best citation::

    score = authority weight x recency x retrieval strength x the domain's reliability weight

``authority`` is how much the kind of source is trusted (official 1.0, wiki 0.5 by default).
``recency`` is 1.0 for the newest effective date in the conflict, 0.8 for older ones and 0.9
when the date is unknown. ``retrieval strength`` is the calibrated, rescaled similarity (0.5
when none was measured). The side with the highest score wins, unless it is not clearly ahead:
scores closer than ``margin`` (or equal, or zero) leave the conflict unresolved, and the answer
then presents both sides. Two official sources that disagree are always a ``policy_conflict``,
even when recency picked a winner, because only a person can fix a contradicting policy.

The result never depends on the order of the input.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date

from rag_system.confidence import ConfidenceThresholds, retrieval_strength
from rag_system.conflicts import ConflictReport, DetectedConflict, answered_claims
from rag_system.schemas import Citation, Claim, ConflictResolution, DomainAnswer

OLDER_FACTOR = 0.8
UNKNOWN_DATE_FACTOR = 0.9
UNKNOWN_SIMILARITY_STRENGTH = 0.5  # no similarity was measured: neither a strength nor a weakness
OFFICIAL = "official"
_AUTHORITY_NAME = {"official": "official policy", "wiki": "a wiki page"}
_FACTORS = ("authority", "recency", "similarity", "weight")  # also the order of a tie


@dataclass(frozen=True)
class _Policy:
    """The scoring knobs shared by every conflict of one resolution run."""

    authority_weights: Mapping[str, float]
    margin: float
    thresholds: ConfidenceThresholds


@dataclass(frozen=True)
class _Scored:
    """One citation with the four factors of its score."""

    citation: Citation
    claim_id: str
    authority: float
    recency: float
    similarity: float
    weight: float

    @property
    def score(self) -> float:
        return self.authority * self.recency * self.similarity * self.weight

    def factor(self, name: str) -> float:
        return float(getattr(self, name))


@dataclass(frozen=True)
class _Side:
    """The claims of a conflict that rest on one source, scored by their best citation."""

    key: str  # doc id of the best citation; "" for claims without a citation
    best: _Scored | None
    claim_ids: tuple[str, ...]
    doc_ids: tuple[str, ...]

    @property
    def score(self) -> float:
        return self.best.score if self.best else 0.0

    @property
    def authority(self) -> str:
        return self.best.citation.authority if self.best else ""


def _recency(effective: date | None, newest: date | None) -> float:
    if effective is None:
        return UNKNOWN_DATE_FACTOR
    return 1.0 if newest is None or effective >= newest else OLDER_FACTOR


def _scored(
    citation: Citation, claim_id: str, newest: date | None, weight: float, policy: _Policy
) -> _Scored:
    similarity = (
        UNKNOWN_SIMILARITY_STRENGTH
        if citation.similarity is None
        else retrieval_strength(citation.similarity, policy.thresholds)
    )
    weights = policy.authority_weights
    return _Scored(
        citation=citation,
        claim_id=claim_id,
        authority=weights.get(citation.authority, min(weights.values())),
        recency=_recency(citation.effective_date, newest),
        similarity=similarity,
        weight=weight,
    )


def _best(candidates: Sequence[_Scored]) -> _Scored | None:
    """The highest-scoring citation; equal scores are ordered by document and chunk id."""
    return min(
        candidates,
        key=lambda s: (-s.score, s.citation.doc_id, s.citation.chunk_id),
        default=None,
    )


def _sides(
    members: Sequence[tuple[str, Claim, float]],
    newest: date | None,
    policy: _Policy,
) -> list[_Side]:
    """Group the claims by the source their best citation comes from, best side first."""
    grouped: dict[str, list[tuple[str, list[_Scored]]]] = {}
    for claim_id, claim, weight in members:
        scored = [_scored(c, claim_id, newest, weight, policy) for c in claim.citations]
        best = _best(scored)
        grouped.setdefault(best.citation.doc_id if best else "", []).append((claim_id, scored))
    sides = []
    for key, items in grouped.items():
        everything = [s for _, scored in items for s in scored]
        sides.append(
            _Side(
                key=key,
                best=_best(everything),
                claim_ids=tuple(sorted(claim_id for claim_id, _ in items)),
                doc_ids=tuple(sorted({s.citation.doc_id for s in everything})),
            )
        )
    return sorted(sides, key=lambda s: (-s.score, s.key))


def _decisive_reason(winner: _Scored, loser: _Scored | None) -> str:
    """Name the factor on which the winner is furthest ahead of the runner-up."""
    if loser is None:
        return "the other side has no source"

    def advantage(name: str) -> float:
        low = loser.factor(name)
        return math.inf if low == 0 else winner.factor(name) / low

    name = max(_FACTORS, key=lambda n: (advantage(n), -_FACTORS.index(n)))
    won, lost = winner.citation, loser.citation
    if name == "authority":
        names = _AUTHORITY_NAME
        return (
            f"{names.get(won.authority, won.authority)} outranks "
            f"{names.get(lost.authority, lost.authority)}"
        )
    if name == "recency":
        newer = won.effective_date.isoformat() if won.effective_date else "unknown"
        older = lost.effective_date.isoformat() if lost.effective_date else "unknown"
        return f"newer effective date ({newer} vs {older})"
    if name == "similarity":
        return (
            f"closer match to the question "
            f"({won.similarity or 0:.2f} vs {lost.similarity or 0:.2f})"
        )
    return f"more reliable domain (weight {winner.weight:.2f} vs {loser.weight:.2f})"


def _resolve_one(
    conflict: DetectedConflict,
    claims: Mapping[str, tuple[str, Claim]],
    weights: Mapping[str, float],
    policy: _Policy,
) -> ConflictResolution:
    ids = sorted(i for i in set(conflict.claim_ids) if i in claims)
    members = [(i, claims[i][1], weights.get(claims[i][0], 1.0)) for i in ids]
    dates = [
        c.effective_date for _, claim, _ in members for c in claim.citations if c.effective_date
    ]
    sides = _sides(members, max(dates, default=None), policy)
    base = {
        "topic": conflict.topic,
        "explanation": conflict.explanation,
        "claim_ids": ids,
        "domains": sorted({claims[i][0] for i in ids}),
        "policy_conflict": sum(1 for s in sides if s.authority == OFFICIAL) >= 2,  # noqa: PLR2004
    }
    all_docs = sorted({d for s in sides for d in s.doc_ids})
    if len(sides) < 2:  # noqa: PLR2004 - a conflict needs two sides
        return ConflictResolution(
            **base,
            resolved=False,
            other_claim_ids=ids,
            other_doc_ids=all_docs,
            reason="the claims rest on the same source: unresolved",
        )
    best, second = sides[0], sides[1]
    if best.score == 0:
        reason = "no usable evidence on either side: unresolved"
    elif best.score == second.score or (best.score - second.score) / best.score < policy.margin:
        reason = f"scores within {policy.margin:.0%}: unresolved"
    else:
        others = sides[1:]
        return ConflictResolution(
            **base,
            resolved=True,
            winner_claim_ids=list(best.claim_ids),
            other_claim_ids=sorted(c for s in others for c in s.claim_ids),
            winner_doc_ids=list(best.doc_ids),
            other_doc_ids=sorted({d for s in others for d in s.doc_ids}),
            reason=_decisive_reason(best.best, second.best) if best.best else "",
        )
    return ConflictResolution(
        **base, resolved=False, other_claim_ids=ids, other_doc_ids=all_docs, reason=reason
    )


def resolve_conflicts(  # noqa: PLR0913 - the report, the facts it refers to and the scoring knobs
    report: ConflictReport,
    answers: Sequence[DomainAnswer],
    weights: Mapping[str, float],
    *,
    authority_weights: Mapping[str, float],
    margin: float,
    thresholds: ConfidenceThresholds,
) -> list[ConflictResolution]:
    """Decide every conflict of ``report``; the result is independent of the input order."""
    claims = answered_claims(answers)
    policy = _Policy(authority_weights, margin, thresholds)
    resolutions = [_resolve_one(conflict, claims, weights, policy) for conflict in report.conflicts]
    return sorted(resolutions, key=lambda r: (r.claim_ids, r.topic))
