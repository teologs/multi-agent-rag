"""Learning from feedback: credit assignment and the weight arithmetic (pure).

Reliability weights are an exponential moving average per domain, kept in ``[0.2, 1.0]`` so a
bad day cannot silence an agent. Feedback becomes *credit steps*, each moving one weight
towards a target:

- **explicit verdict** good / wrong / incomplete: that domain only, target 1.0 / 0.0 / 0.5,
  rate 0.2.
- **overall rating** (when there is no explicit verdict): each domain that contributed
  (``citations_used > 0``) moves towards 1.0 (up) or 0.0 (down) at rate 0.1 x its share of
  all citations used. One exception: a "down" rating that names missing domains (and has no
  verdict) changes no weight, see the last point.
- a domain that contributed nothing (no evidence, error, timeout, unavailable) is not changed
  by the overall rating.
- a conflict loser's dropped claims get no penalty: their markers are not in ``citations_used``.
- **missing domains** are routing feedback: they move the routing bias of the named domains.
  When the rating is "down", there is no verdict and a domain is missing, the missing domain is
  the stated reason for the bad answer, so no agent weight changes either: the agents that did
  answer were not at fault. An "up" rating with missing domains still credits the contributing
  agents.

Explicit verdicts replace the spread of the overall rating: "the compliance part is wrong" must
not also punish the agent that was right.

| rating | verdicts | missing domains | agent weights | routing bias |
|---|---|---|---|---|
| any | given | any | the judged domains only | named domains |
| up | none | none or some | contributing domains towards 1.0 | named domains |
| down | none | none | contributing domains towards 0.0 | none |
| down | none | some | unchanged | named domains |
"""

from collections.abc import Sequence

from rag_system.records import (
    CreditResult,
    CreditStep,
    DomainVerdict,
    QueryLogEntry,
    Rating,
    Verdict,
)

LR_EXPLICIT = 0.2
LR_OVERALL = 0.1
WEIGHT_MIN = 0.2
WEIGHT_MAX = 1.0
BIAS_STEP = 0.1
VERDICT_TARGET: dict[Verdict, float] = {"good": 1.0, "wrong": 0.0, "incomplete": 0.5}


def clamp_weight(weight: float) -> float:
    """Keep a weight inside its allowed range."""
    return max(WEIGHT_MIN, min(WEIGHT_MAX, weight))


def ema_step(weight: float, target: float, rate: float) -> float:
    """The weight after moving towards ``target`` at ``rate`` (clamped)."""
    return clamp_weight((1 - rate) * weight + rate * target)


def ema_undo(weight: float, target: float, rate: float) -> float:
    """Approximately undo ``ema_step``: exact if nothing else changed the weight since."""
    return clamp_weight((weight - rate * target) / (1 - rate))


def credit_assignment(  # noqa: PLR0913 - the feedback's parts and two learning rates
    entry: QueryLogEntry,
    rating: Rating,
    verdicts: Sequence[DomainVerdict] = (),
    missing_domains: Sequence[str] = (),
    *,
    lr_explicit: float = LR_EXPLICIT,
    lr_overall: float = LR_OVERALL,
) -> CreditResult:
    """Turn one piece of feedback on a logged query into weight updates (see the module table)."""
    if verdicts:
        steps = [
            CreditStep(domain=v.domain, target=VERDICT_TARGET[v.verdict], rate=lr_explicit)
            for v in verdicts
        ]
    elif rating == "down" and missing_domains:
        steps = []  # the missing domain is the reason; the agents that answered were not at fault
    else:
        contributing = entry.contributing()
        total = sum(contributing.values())
        target = 1.0 if rating == "up" else 0.0
        steps = (
            [
                CreditStep(domain=domain, target=target, rate=lr_overall * cited / total)
                for domain, cited in sorted(contributing.items())
            ]
            if total
            else []
        )
    return CreditResult(steps=steps, missing_domains=list(dict.fromkeys(missing_domains)))
