"""Labelled calibration questions and the pure analysis behind ``scripts/calibrate.py``.

``data/probes/calibration.yaml`` holds about thirty hand-written questions with a label:

- ``answerable``: the corpus answers it (``expected_doc_ids``);
- ``unanswerable``: in scope but deliberately not covered; must never be reported as ``high``;
- ``conflict``: two sources disagree; either a winning document is named or it is unresolved;
- ``no_conflict``: looks like a conflict but the scopes differ; must not be flagged.

The script runs every question through the real system and stores the raw numbers, so the
functions here work on those stored numbers and never need the network.
"""

import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, Field, model_validator

from rag_system.probes import PROBES_DIR

Label = Literal["answerable", "unanswerable", "conflict", "no_conflict"]
CALIBRATION_FILE = PROBES_DIR / "calibration.yaml"
LEVEL_ORDER = {"low": 0, "medium": 1, "high": 2}


class CalibrationQuestion(BaseModel):
    """One labelled question."""

    id: str
    question: str
    label: Label
    expected_doc_ids: list[str] = []
    expected_winner_doc_id: str | None = None
    unresolved: bool = False

    @model_validator(mode="after")
    def _fields_match_the_label(self) -> Self:
        if self.label == "answerable" and not self.expected_doc_ids:
            raise ValueError(f"{self.id}: an answerable question needs expected_doc_ids")
        if self.label == "conflict" and bool(self.expected_winner_doc_id) == self.unresolved:
            raise ValueError(f"{self.id}: a conflict needs a winner or unresolved: true, not both")
        if self.label not in ("answerable", "conflict") and (
            self.expected_doc_ids or self.expected_winner_doc_id or self.unresolved
        ):
            raise ValueError(f"{self.id}: {self.label} takes no expectations")
        return self


def load_calibration(path: Path = CALIBRATION_FILE) -> list[CalibrationQuestion]:
    """Read and validate the labelled questions (ids must be unique)."""
    raw = yaml.safe_load(path.read_text("utf-8"))
    questions = [CalibrationQuestion.model_validate(item) for item in raw]
    ids = [q.id for q in questions]
    if len(set(ids)) != len(ids):
        raise ValueError("calibration question ids must be unique")
    return questions


@dataclass(frozen=True)
class RunScores:
    """The numbers one question produced (stored raw, so thresholds can be re-picked later)."""

    question_id: str
    label: Label
    overall_score: float | None
    domain_scores: dict[str, float]
    errors: int = 0


def score_summary(scores: Sequence[float]) -> dict[str, float]:
    """Min, median and max of a list of scores (zeros for an empty list)."""
    if not scores:
        return {"min": 0.0, "median": 0.0, "max": 0.0}
    return {"min": min(scores), "median": statistics.median(scores), "max": max(scores)}


def threshold_grid(
    runs: Sequence[RunScores], lows: Sequence[float], highs: Sequence[float]
) -> list[dict[str, float]]:
    """For each valid ``(low, high)`` pair: unanswerable answers that would be high, answerable low.

    The first number must be 0 (a gap never looks confident); the second is minimised. Each
    question counts once, by its overall score.
    """
    unanswerable = [r.overall_score for r in runs if r.label == "unanswerable"]
    answerable = [r.overall_score for r in runs if r.label == "answerable"]
    rows = []
    for low in lows:
        for high in highs:
            if not low < high:
                continue
            rows.append(
                {
                    "low": low,
                    "high": high,
                    "unanswerable_high": sum(
                        1 for s in unanswerable if s is not None and s >= high
                    ),
                    "answerable_low": sum(1 for s in answerable if s is None or s < low),
                }
            )
    return rows


@dataclass(frozen=True)
class ConflictOutcome:
    """What the system reported for one conflict or no-conflict question."""

    question_id: str
    label: Label
    flagged: bool
    resolved: bool
    winner_doc_ids: tuple[str, ...] = ()


def conflict_report(
    questions: Sequence[CalibrationQuestion], outcomes: Sequence[ConflictOutcome]
) -> dict[str, int]:
    """Found, missed, false positives (scope traps flagged) and correct winners."""
    by_id = {q.id: q for q in questions}
    report = {"found": 0, "missed": 0, "false_positives": 0, "winner_correct": 0, "winner_wrong": 0}
    for outcome in outcomes:
        question = by_id[outcome.question_id]
        if question.label == "no_conflict":
            report["false_positives"] += int(outcome.flagged)
        elif question.label == "conflict":
            if not outcome.flagged:
                report["missed"] += 1
                continue
            report["found"] += 1
            if question.unresolved:
                correct = not outcome.resolved
            else:
                correct = (
                    outcome.resolved and question.expected_winner_doc_id in outcome.winner_doc_ids
                )
            report["winner_correct" if correct else "winner_wrong"] += 1
    return report


class RunRecord(BaseModel):
    """The raw outcome of one question, as stored in ``eval/calibration/<date>.json``.

    Stored raw (scores, not levels) so thresholds can be re-picked without new model calls.
    """

    question_id: str
    label: Label
    error: str | None = None
    overall_score: float | None = None
    overall_level: str | None = None
    domain_scores: dict[str, float] = Field(default_factory=dict)
    domain_status: dict[str, str] = Field(default_factory=dict)
    domain_support: dict[str, str] = Field(
        default_factory=dict,
        description="The answering model's own judgement per domain that answered "
        "(full, partial or none); absent in runs recorded before it existed",
    )
    capped_domains: list[str] = Field(
        default_factory=list, description="Domains whose level that judgement lowered"
    )
    cited_doc_ids: list[str] = Field(default_factory=list)
    conflict_status: str = "ok"
    conflicts: list[dict[str, object]] = Field(default_factory=list)
    escalation_reasons: list[str] = Field(default_factory=list)
    answer_excerpt: str = ""

    def scores(self) -> RunScores:
        """The numbers the threshold grid needs."""
        return RunScores(
            self.question_id,
            self.label,
            self.overall_score,
            self.domain_scores,
            errors=int(self.error is not None),
        )

    def outcome(self) -> ConflictOutcome:
        """What the system reported about conflicts for this question."""
        winners: list[str] = []
        for conflict in self.conflicts:
            raw = conflict.get("winner_doc_ids", [])
            winners += [str(d) for d in raw] if isinstance(raw, list) else []
        return ConflictOutcome(
            self.question_id,
            self.label,
            flagged=bool(self.conflicts),
            resolved=any(bool(c.get("resolved")) for c in self.conflicts),
            winner_doc_ids=tuple(winners),
        )


def per_label_summary(records: Sequence[RunRecord]) -> dict[str, dict[str, float]]:
    """Min, median and max of the domain scores of every label (errors are left out)."""
    by_label: dict[str, list[float]] = {}
    for record in records:
        if record.error is None:
            by_label.setdefault(record.label, []).extend(record.domain_scores.values())
    return {label: score_summary(sorted(scores)) for label, scores in sorted(by_label.items())}


def support_by_label(records: Sequence[RunRecord]) -> dict[str, dict[str, int]]:
    """How often the answering models said full, partial or none, per label.

    This shows whether the self-assessment separates answerable from unanswerable questions:
    an unanswerable question that is answered at all should mostly say ``partial`` or ``none``.
    Errors and runs recorded without the judgement are left out.
    """
    counts: dict[str, dict[str, int]] = {}
    for record in records:
        if record.error is not None:
            continue
        for support in record.domain_support.values():
            per_label = counts.setdefault(record.label, {"full": 0, "partial": 0, "none": 0})
            per_label[support] = per_label.get(support, 0) + 1
    return dict(sorted(counts.items()))
