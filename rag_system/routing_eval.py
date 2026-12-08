"""Scoring for the labelled routing set: does the classifier pick the right domains?

Three numbers, computed over all cases:

- exact match: the predicted domain set equals the expected set (out of scope = empty set);
- recall: of the domains that were needed, how many were selected (a miss loses part of
  the answer);
- precision: of the domains selected, how many were needed (an extra domain costs one search).
"""

from dataclasses import dataclass, field
from pathlib import Path

import yaml
from pydantic import BaseModel

from rag_system.models import Domain

PROBES_PATH = Path(__file__).resolve().parent.parent / "data" / "probes" / "routing.yaml"


class RoutingCase(BaseModel):
    """One labelled routing question and the domains that should be selected."""

    id: str
    question: str
    expected: set[Domain]


def load_cases(path: Path = PROBES_PATH) -> list[RoutingCase]:
    """Read the labelled cases from a YAML file."""
    return [RoutingCase.model_validate(item) for item in yaml.safe_load(path.read_text("utf-8"))]


@dataclass
class RoutingScore:
    """Routing quality numbers plus the cases that were routed wrongly."""

    exact_match: float
    recall: float
    precision: float
    mistakes: list[tuple[RoutingCase, set[Domain]]] = field(default_factory=list)


def score_routing(cases: list[RoutingCase], predicted: dict[str, set[Domain]]) -> RoutingScore:
    """Compare ``predicted`` (case id -> selected domains) with the expected sets."""
    exact = 0
    needed = found = chosen = chosen_needed = 0
    mistakes: list[tuple[RoutingCase, set[Domain]]] = []
    for case in cases:
        got = predicted[case.id]
        if got == case.expected:
            exact += 1
        else:
            mistakes.append((case, got))
        needed += len(case.expected)
        found += len(case.expected & got)
        chosen += len(got)
        chosen_needed += len(case.expected & got)
    return RoutingScore(
        exact_match=exact / len(cases),
        recall=found / needed if needed else 1.0,
        precision=chosen_needed / chosen if chosen else 1.0,
        mistakes=mistakes,
    )
