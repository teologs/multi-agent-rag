"""Conflict resolution: deterministic code decides which side of a conflict to prefer.

For each conflict the detector found, every side (the claims resting on one source) gets a
score from its best citation::

    score = authority x precedence x recency x retrieval strength x domain reliability
            x document reliability

``authority`` is how much the kind of source is trusted (official 1.0, wiki 0.5 by default).
``precedence`` is how much the domain matters when sources disagree: a fixed number per
domain (``DomainConfig.precedence``, compliance above the rest), so "compliance outranks the
wiki" is a rule of the configuration and no learned number can overturn it. ``recency`` is 1.0
for the newest effective date in the conflict, 0.8 for older ones and 0.9 when the date is
unknown. ``retrieval strength`` is the calibrated, rescaled similarity (0.5 when none was
measured). ``domain reliability`` and ``document reliability`` are the learned weights: the
second one is what tells two documents of the same domain apart (a document users reported as
incorrect loses to the one they did not). Every factor is 1.0 when nothing is known.

The side with the highest score wins, unless it is not clearly ahead:
scores closer than ``margin`` (or equal, or zero) leave the conflict unresolved, and the answer
then presents both sides. Two official sources that disagree are always a ``policy_conflict``,
even when recency picked a winner, because only a person can fix a contradicting policy.

The result never depends on the order of the input.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date

from rag_system.confidence import ConfidenceThresholds, retrieval_strength
from rag_system.conflicts import ConflictReport, DetectedConflict, answered_claims
from rag_system.records import NEUTRAL_WEIGHT, DocumentKey
from rag_system.schemas import Citation, Claim, ConflictResolution, DomainAnswer

OLDER_FACTOR = 0.8
UNKNOWN_DATE_FACTOR = 0.9
UNKNOWN_SIMILARITY_STRENGTH = 0.5  # no similarity was measured: neither a strength nor a weakness
OFFICIAL = "official"
_AUTHORITY_NAME = {"official": "official policy", "wiki": "a wiki page"}
# the factors of a score, also the order in which a tie between their advantages is broken
_FACTORS = ("authority", "precedence", "recency", "similarity", "weight", "document")


@dataclass(frozen=True)
class _Policy:
    """The scoring knobs shared by every conflict of one resolution run."""

    authority_weights: Mapping[str, float]
    precedence: Mapping[str, float]
    document_weights: Mapping[DocumentKey, float]
    margin: float
    thresholds: ConfidenceThresholds


@dataclass(frozen=True)
class _Member:
    """A claim of a conflict, with the domain it came from and that domain's reliability."""

    claim_id: str
    claim: Claim
    domain: str
    weight: float


@dataclass(frozen=True)
class _Scored:
    """One citation with the factors of its score."""

    citation: Citation
    claim_id: str
    domain: str
    authority: float
    precedence: float
    recency: float
    similarity: float
    weight: float  # the reliability of the domain
    document: float  # the reliability of the cited document version

    @property
    def score(self) -> float:
        return (
            self.authority
            * self.precedence
            * self.recency
            * self.similarity
            * self.weight
            * self.document
        )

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


def _scored(citation: Citation, member: _Member, newest: date | None, policy: _Policy) -> _Scored:
    similarity = (
        UNKNOWN_SIMILARITY_STRENGTH
        if citation.similarity is None
        else retrieval_strength(citation.similarity, policy.thresholds)
    )
    weights = policy.authority_weights
    return _Scored(
        citation=citation,
        claim_id=member.claim_id,
        domain=member.domain,
        authority=weights.get(citation.authority, min(weights.values())),
        precedence=policy.precedence.get(member.domain, NEUTRAL_WEIGHT),
        recency=_recency(citation.effective_date, newest),
        similarity=similarity,
        weight=member.weight,
        document=policy.document_weights.get(
            DocumentKey(citation.doc_id, citation.version), NEUTRAL_WEIGHT
        ),
    )


def _best(candidates: Sequence[_Scored]) -> _Scored | None:
    """The highest-scoring citation; equal scores are ordered by document and chunk id."""
    return min(
        candidates,
        key=lambda s: (-s.score, s.citation.doc_id, s.citation.chunk_id),
        default=None,
    )


def _sides(members: Sequence[_Member], newest: date | None, policy: _Policy) -> list[_Side]:
    """Group the claims by the source their best citation comes from, best side first."""
    grouped: dict[str, list[tuple[str, list[_Scored]]]] = {}
    for member in members:
        scored = [_scored(c, member, newest, policy) for c in member.claim.citations]
        best = _best(scored)
        grouped.setdefault(best.citation.doc_id if best else "", []).append(
            (member.claim_id, scored)
        )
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


def _authority_reason(winner: _Scored, loser: _Scored) -> str:
    won, lost = winner.citation.authority, loser.citation.authority
    return f"{_AUTHORITY_NAME.get(won, won)} outranks {_AUTHORITY_NAME.get(lost, lost)}"


def _precedence_reason(winner: _Scored, loser: _Scored) -> str:
    return (
        f"{winner.domain} outranks {loser.domain} "
        f"(domain precedence {winner.precedence:.2f} vs {loser.precedence:.2f})"
    )


def _recency_reason(winner: _Scored, loser: _Scored) -> str:
    newer = winner.citation.effective_date
    older = loser.citation.effective_date
    return (
        f"newer effective date ({newer.isoformat() if newer else 'unknown'} "
        f"vs {older.isoformat() if older else 'unknown'})"
    )


def _similarity_reason(winner: _Scored, loser: _Scored) -> str:
    return (
        f"closer match to the question "
        f"({winner.citation.similarity or 0:.2f} vs {loser.citation.similarity or 0:.2f})"
    )


def _weight_reason(winner: _Scored, loser: _Scored) -> str:
    return f"more reliable domain (weight {winner.weight:.2f} vs {loser.weight:.2f})"


def _document_reason(winner: _Scored, loser: _Scored) -> str:
    cited = loser.citation
    return f"document {cited.doc_id} v{cited.version} is distrusted ({loser.document:.2f})"


_REASONS: dict[str, Callable[[_Scored, _Scored], str]] = {
    "authority": _authority_reason,
    "precedence": _precedence_reason,
    "recency": _recency_reason,
    "similarity": _similarity_reason,
    "weight": _weight_reason,
    "document": _document_reason,
}


def _decisive_reason(winner: _Scored, loser: _Scored | None) -> str:
    """Name the factor on which the winner is furthest ahead of the runner-up."""
    if loser is None:
        return "the other side has no source"

    def advantage(name: str) -> float:
        low = loser.factor(name)
        return math.inf if low == 0 else winner.factor(name) / low

    name = max(_FACTORS, key=lambda n: (advantage(n), -_FACTORS.index(n)))
    return _REASONS[name](winner, loser)


def _resolve_one(
    conflict: DetectedConflict,
    claims: Mapping[str, tuple[str, Claim]],
    weights: Mapping[str, float],
    policy: _Policy,
) -> ConflictResolution:
    ids = sorted(i for i in set(conflict.claim_ids) if i in claims)
    members = [
        _Member(i, claims[i][1], claims[i][0], weights.get(claims[i][0], NEUTRAL_WEIGHT))
        for i in ids
    ]
    dates = [c.effective_date for m in members for c in m.claim.citations if c.effective_date]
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
    precedence: Mapping[str, float] | None = None,
    document_weights: Mapping[DocumentKey, float] | None = None,
) -> list[ConflictResolution]:
    """Decide every conflict of ``report``; the result is independent of the input order.

    ``weights`` is the reliability of each domain, ``precedence`` the fixed importance of each
    domain and ``document_weights`` the learned reliability of document versions; what is not
    listed counts 1.0.
    """
    claims = answered_claims(answers)
    policy = _Policy(
        authority_weights, precedence or {}, document_weights or {}, margin, thresholds
    )
    resolutions = [_resolve_one(conflict, claims, weights, policy) for conflict in report.conflicts]
    return sorted(resolutions, key=lambda r: (r.claim_ids, r.topic))
