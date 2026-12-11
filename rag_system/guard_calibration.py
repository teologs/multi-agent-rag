"""The pure analysis behind ``scripts/calibrate_guard.py``: where to put the guard's similarity bar.

The script measures, for each labelled question and each domain, how close the domain's best
chunk is to the question (embedding calls only, no chat model). Every (question, domain) pair
then belongs to one of two groups:

- **needed**: the domain is in the question's expected routing. A classifier that missed it
  would lose part of the answer; the guard must add it, so its similarity should clear the bar;
- **unneeded**: the domain is not expected for an in-scope question. If the classifier did not
  choose it either, the guard asking it anyway costs one agent run and a possible distraction;
  its similarity should stay under the bar.

Out-of-scope questions have no needed domain and the guard never runs for them; they are kept
apart and only show how close unrelated questions come to the corpus.

``sweep`` counts, for each candidate bar, how many needed pairs clear it (the recall the guard
could give; also for the compliance domain of the "rule in another domain" questions, the miss
the classifier prompt warns about) and how many unneeded pairs clear it (the wrong additions).
A bar can be wrong for two reasons and the numbers say which: too low adds domains nobody
needed, too high misses the domains it exists for. ``recommend`` picks the lowest bar whose
wrong-addition rate is at most a stated share: the lowest, because a missed domain costs more
than an extra one.
"""

import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from rag_system.models import Domain


@dataclass(frozen=True)
class QuestionProbe:
    """One labelled question with the best-chunk similarity of every domain."""

    id: str
    question: str
    expected: frozenset[Domain]  # the routing a correct classifier gives (empty: out of scope)
    similarity: Mapping[Domain, float]
    doc_id: Mapping[Domain, str]

    @property
    def in_scope(self) -> bool:
        """True when at least one domain is expected."""
        return bool(self.expected)


@dataclass(frozen=True)
class SweepPoint:
    """What one candidate bar would do on the labelled questions."""

    bar: float
    needed_cleared: int
    needed_total: int
    unneeded_cleared: int
    unneeded_total: int
    questions_with_a_wrong_addition: int
    in_scope_questions: int
    out_of_scope_cleared: int
    out_of_scope_total: int
    hidden_cleared: int = 0
    hidden_total: int = 0

    @property
    def recall(self) -> float:
        """Share of needed (question, domain) pairs the guard would add."""
        return self.needed_cleared / self.needed_total if self.needed_total else 1.0

    @property
    def hidden_recall(self) -> float:
        """Share of the "rule in another domain" misses the guard would add."""
        return self.hidden_cleared / self.hidden_total if self.hidden_total else 1.0

    @property
    def wrong_rate(self) -> float:
        """Share of unneeded pairs the guard would add."""
        return self.unneeded_cleared / self.unneeded_total if self.unneeded_total else 0.0


def needed(rows: Iterable[QuestionProbe]) -> list[float]:
    """The similarities of the domains each in-scope question needs."""
    return [r.similarity[d] for r in rows for d in sorted(r.expected, key=str)]


def hidden(rows: Iterable[QuestionProbe], prefix: str = "rule-") -> list[float]:
    """The compliance similarity of the "rule in another domain" questions.

    These (ids starting with ``prefix`` in ``data/probes/routing.yaml``) sound like an engineering
    or business question while the governing rule lives in compliance: the miss the classifier
    prompt warns about and the case the guard exists for.
    """
    return [r.similarity[Domain.COMPLIANCE] for r in rows if r.id.startswith(prefix)]


def unneeded(rows: Iterable[QuestionProbe]) -> list[float]:
    """The similarities of the domains an in-scope question does not need."""
    return [s for r in rows if r.in_scope for d, s in r.similarity.items() if d not in r.expected]


def out_of_scope(rows: Iterable[QuestionProbe]) -> list[float]:
    """The similarities of every domain for the questions no domain should answer."""
    return [s for r in rows if not r.in_scope for s in r.similarity.values()]


def distribution(values: Sequence[float]) -> dict[str, float | int]:
    """Count, extremes, quartiles and the 10th and 90th percentiles of ``values``."""
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    cuts = statistics.quantiles(ordered, n=20, method="inclusive") if len(ordered) > 1 else []
    quartiles = statistics.quantiles(ordered, n=4, method="inclusive") if len(ordered) > 1 else []

    def at(cut: list[float], index: int) -> float:
        return round(cut[index] if cut else ordered[0], 4)

    return {
        "n": len(ordered),
        "min": round(ordered[0], 4),
        "p10": at(cuts, 1),
        "p25": at(quartiles, 0),
        "median": round(statistics.median(ordered), 4),
        "mean": round(statistics.fmean(ordered), 4),
        "p75": at(quartiles, 2),
        "p90": at(cuts, 17),
        "max": round(ordered[-1], 4),
    }


def sweep(rows: Sequence[QuestionProbe], bars: Iterable[float]) -> list[SweepPoint]:
    """The effect of each bar in ``bars`` on the labelled questions."""
    need, spare, outside = needed(rows), unneeded(rows), out_of_scope(rows)
    rules = hidden(rows)
    in_scope = [r for r in rows if r.in_scope]
    return [
        SweepPoint(
            bar=round(bar, 4),
            needed_cleared=sum(s >= bar for s in need),
            needed_total=len(need),
            unneeded_cleared=sum(s >= bar for s in spare),
            unneeded_total=len(spare),
            questions_with_a_wrong_addition=sum(
                any(s >= bar for d, s in r.similarity.items() if d not in r.expected)
                for r in in_scope
            ),
            in_scope_questions=len(in_scope),
            out_of_scope_cleared=sum(s >= bar for s in outside),
            out_of_scope_total=len(outside),
            hidden_cleared=sum(s >= bar for s in rules),
            hidden_total=len(rules),
        )
        for bar in bars
    ]


def recommend(points: Sequence[SweepPoint], max_wrong_rate: float) -> float | None:
    """The lowest bar whose wrong-addition rate is at most ``max_wrong_rate``; None if none is."""
    return next(
        (p.bar for p in sorted(points, key=lambda p: p.bar) if p.wrong_rate <= max_wrong_rate), None
    )


def added_by_guard(
    chosen: Iterable[Domain], similarity: Mapping[Domain, float], bar: float
) -> list[Domain]:
    """The domains the guard adds to a routing of ``chosen`` at ``bar`` (domain order)."""
    asked = set(chosen)
    return [d for d in Domain if d not in asked and similarity.get(d, 0.0) >= bar]
