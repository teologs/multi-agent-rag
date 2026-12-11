"""Learning from feedback: the policy, credit assignment and the weight arithmetic (pure).

What the system learns is *trust*, in two places: how far a domain's answers can be relied on
(``agent_weights``) and how far one document can (``document_weights``, keyed by document and
version). Both are an exponential moving average kept inside a range (by default ``[0.2, 1.0]``)
so a bad day cannot silence an agent or a document. Feedback becomes *credit steps*, each
moving one weight towards a target. Every number involved lives in one frozen
``LearningPolicy``; this module has no constants of its own, so changing how the system learns
is a change of data.

A single click is a noisy signal: a user can say a source is incorrect, but cannot say where
the pipeline failed (routing, retrieval, a gap, the answer or the document). So one click moves
at most the weight of the document the user pointed at, never a domain. Domain reliability
moves only on an expert verdict and on the offline review (``review``), which reads the logged
trace of many answers before it proposes a change.

What users can say, and what it does (defaults):

| input | effect | acts on |
|---|---|---|
| flag ``incorrect`` on a source | that document towards 0.0, rate 0.2 | document |
| flag ``not_relevant`` on a source | stored for the offline review | nothing |
| flag ``did_not_answer`` | stored for the offline review | nothing |
| flag ``missing_information`` | stored for the offline review | nothing |
| rating up or down, no flags | counted in the metrics | nothing |
| comment | stored, never read while answering; read by the offline review | nothing |
| expert verdict good, wrong, incomplete | that domain towards 1.0, 0.0, 0.5, rate 0.2 | domain |

The effects ``weight_of_cited_domain`` (a flagged source moves its domain) and
``weight_of_contributors`` (a spread over the domains that contributed to the answer, rate 0.1
x citation share) are still available as data: a policy can give a flag one of them, or give a
rating a target, without a code change. The defaults use neither.

Routing is not learned. A domain the classifier missed is the routing guard's job, at answer
time and with no users needed (``routing_guard``).

Rules that hold for every row:

- Several judgements about one domain (a verdict and a flag that moves its domain) count once:
  the harshest target wins. The same holds for several flags on one document. One answer can
  move a weight only once per step, however many sources the user flags.
- A document flagged ``incorrect`` several times in one answer, in different sections, is one
  judgement of that document.
- A domain that contributed nothing (no evidence, error, timeout, unavailable) is not changed
  by a spread over the contributors, and a conflict loser's dropped claims get no penalty:
  their markers are not in ``citations_used``.
- A judged domain or document is excluded from a spread: it was already blamed for itself, and
  a rating that only reports missing information (a record-only flag) judges nobody and moves
  nothing.

The offline review has its own numbers here as well: how many independent reports must agree
before a weight is proposed, the rate of its steps and where they pull.
"""

from collections.abc import Mapping, Sequence
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from rag_system.records import (
    CreditResult,
    CreditStep,
    DocumentKey,
    DomainVerdict,
    FlagName,
    QueryLogEntry,
    Rating,
    ResolvedFlag,
    Verdict,
)

FlagEffect = Literal[
    "weight_of_cited_document",  # the weight of the document the flagged source comes from
    "weight_of_cited_domain",  # a verdict for the domain of the flagged source
    "weight_of_contributors",  # a spread over the domains that contributed to the answer
    "record_only",  # stored for a human and the offline review to read; changes no number
]


class FlagRule(BaseModel):
    """What one flag does: the kind of effect and, for a weight effect, where it pulls."""

    model_config = ConfigDict(frozen=True)

    effect: FlagEffect
    target: float = Field(0.0, ge=0, le=1, description="Weight target of a weight effect")


DEFAULT_VERDICT_TARGETS: dict[Verdict, float] = {"good": 1.0, "wrong": 0.0, "incomplete": 0.5}
# None: a rating alone only counts in the metrics. A number makes it pull the contributors.
DEFAULT_RATING_TARGETS: dict[Rating, float | None] = {"up": None, "down": None}
DEFAULT_FLAG_RULES: dict[FlagName, FlagRule] = {
    "incorrect": FlagRule(effect="weight_of_cited_document", target=0.0),
    "not_relevant": FlagRule(effect="record_only"),
    "did_not_answer": FlagRule(effect="record_only"),
    "missing_information": FlagRule(effect="record_only"),
}


class LearningPolicy(BaseModel):
    """Every tunable number of the learning mechanism, in one immutable object.

    Built from the settings by ``wiring.create_learning_policy``; the defaults are the values
    the system was tuned with. ``flag_rules`` is the table from a flag to its effect. The
    ``review_*`` and ``lr_review`` fields belong to the offline review: it needs at least
    ``review_min_reports`` independent feedback items to agree before it proposes a weight, each
    of them moves the weight one step of rate ``lr_review``, and a document found wrong or an
    answer found unfaithful to its own sources pulls to the given target.
    """

    model_config = ConfigDict(frozen=True)

    lr_explicit: float = Field(0.2, gt=0, lt=1, description="Rate of a verdict or a source flag")
    lr_overall: float = Field(
        0.1, gt=0, lt=1, description="Rate of an overall judgement, shared by the citation shares"
    )
    lr_review: float = Field(0.2, gt=0, lt=1, description="Rate of one report of the review")
    weight_min: float = Field(0.2, ge=0, lt=1, description="A weight never drops below this")
    weight_max: float = Field(1.0, gt=0, le=1, description="A weight never rises above this")
    review_min_reports: int = Field(
        2, ge=1, description="Independent feedback items that must agree before a proposal"
    )
    review_document_target: float = Field(0.0, ge=0, le=1, description="Pull of a wrong document")
    review_domain_target: float = Field(
        0.0, ge=0, le=1, description="Pull of a domain that answered unfaithfully to its sources"
    )
    verdict_targets: Mapping[Verdict, float] = Field(
        default_factory=lambda: dict(DEFAULT_VERDICT_TARGETS)
    )
    rating_targets: Mapping[Rating, float | None] = Field(
        default_factory=lambda: dict(DEFAULT_RATING_TARGETS),
        description="Where a rating without flags or verdicts pulls the contributing domains; "
        "None leaves them alone",
    )
    flag_rules: Mapping[FlagName, FlagRule] = Field(
        default_factory=lambda: dict(DEFAULT_FLAG_RULES)
    )

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        """A usable range, and a target or rule for everything a user can send."""
        if not self.weight_min < self.weight_max:
            raise ValueError("weight_min must be lower than weight_max")
        tables: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
            "verdict_targets": (tuple(DEFAULT_VERDICT_TARGETS), tuple(self.verdict_targets)),
            "rating_targets": (tuple(DEFAULT_RATING_TARGETS), tuple(self.rating_targets)),
            "flag_rules": (tuple(DEFAULT_FLAG_RULES), tuple(self.flag_rules)),
        }
        gaps = {
            name: sorted(set(needed) - set(given))
            for name, (needed, given) in tables.items()
            if set(needed) - set(given)
        }
        if gaps:
            raise ValueError(f"the policy has no entry for: {gaps}")
        targets = [*self.verdict_targets.values(), *self.rating_targets.values()]
        if any(t is not None and not 0 <= t <= 1 for t in targets):
            raise ValueError("every target must be between 0 and 1")
        return self


DEFAULT_POLICY = LearningPolicy()


def clamp_weight(weight: float, policy: LearningPolicy = DEFAULT_POLICY) -> float:
    """Keep a weight inside the policy's range."""
    return max(policy.weight_min, min(policy.weight_max, weight))


def ema_step(
    weight: float, target: float, rate: float, policy: LearningPolicy = DEFAULT_POLICY
) -> float:
    """The weight after moving towards ``target`` at ``rate`` (clamped)."""
    return clamp_weight((1 - rate) * weight + rate * target, policy)


def ema_undo(
    weight: float, target: float, rate: float, policy: LearningPolicy = DEFAULT_POLICY
) -> float:
    """Approximately undo ``ema_step``: exact if nothing else changed the weight since."""
    return clamp_weight((weight - rate * target) / (1 - rate), policy)


def _judged_domains(
    verdicts: Sequence[DomainVerdict], flags: Sequence[ResolvedFlag], policy: LearningPolicy
) -> dict[str, float]:
    """The target of every domain somebody judged; the harshest judgement of a domain wins."""
    targets: dict[str, list[float]] = {}
    for verdict in verdicts:
        targets.setdefault(verdict.domain, []).append(policy.verdict_targets[verdict.verdict])
    for flag in flags:
        rule = policy.flag_rules[flag.flag]
        if rule.effect == "weight_of_cited_domain" and flag.domain is not None:
            targets.setdefault(flag.domain, []).append(rule.target)
    return {domain: min(values) for domain, values in targets.items()}


def _judged_documents(
    flags: Sequence[ResolvedFlag], policy: LearningPolicy
) -> dict[DocumentKey, float]:
    """The target of every document a flag points at; the harshest flag on a document wins."""
    targets: dict[DocumentKey, list[float]] = {}
    for flag in flags:
        rule = policy.flag_rules[flag.flag]
        if rule.effect == "weight_of_cited_document" and flag.document is not None:
            targets.setdefault(flag.document, []).append(rule.target)
    return {key: min(values) for key, values in targets.items()}


def _spread_target(
    rating: Rating,
    judged: bool,
    flags: Sequence[ResolvedFlag],
    reports_only: bool,
    policy: LearningPolicy,
) -> float | None:
    """Where the contributing domains are pulled, or None when they are left alone."""
    overall = [
        rule.target
        for flag in flags
        if (rule := policy.flag_rules[flag.flag]).effect == "weight_of_contributors"
    ]
    if overall:
        return min(overall)
    if judged or (rating == "down" and reports_only):
        return None
    return policy.rating_targets[rating]


def credit_assignment(
    entry: QueryLogEntry,
    rating: Rating,
    verdicts: Sequence[DomainVerdict] = (),
    *,
    flags: Sequence[ResolvedFlag] = (),
    policy: LearningPolicy = DEFAULT_POLICY,
) -> CreditResult:
    """Turn one piece of feedback on a logged query into weight updates.

    The steps come domain steps first, then document steps, each in key order.
    """
    judged = _judged_domains(verdicts, flags, policy)
    documents = _judged_documents(flags, policy)
    steps = [
        CreditStep(domain=domain, target=target, rate=policy.lr_explicit)
        for domain, target in sorted(judged.items())
    ]
    steps += [
        CreditStep.for_document(key, target, policy.lr_explicit)
        for key, target in sorted(documents.items())
    ]
    reports_only = any(policy.flag_rules[f.flag].effect == "record_only" for f in flags)
    spread = _spread_target(rating, bool(judged or documents), flags, reports_only, policy)
    if spread is not None:
        contributing = {d: n for d, n in entry.contributing().items() if d not in judged}
        total = sum(entry.contributing().values())
        steps += [
            CreditStep(domain=domain, target=spread, rate=policy.lr_overall * cited / total)
            for domain, cited in sorted(contributing.items())
        ]
    return CreditResult(steps=steps)
