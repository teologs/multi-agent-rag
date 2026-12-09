"""The regression gate: a run against a committed baseline, with tolerances from measured noise.

A tolerance is how far a metric may move in the bad direction before the gate fails. It is
written the way a person reads it: ``-0.05`` (may drop by 0.05), ``+0.0`` (may not rise at all),
``+30%`` (may rise by 30% of the baseline). Which direction is bad comes from the metric.
Runs of different data, judge or embeddings are not comparable and are refused, not judged.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from rag_system.errors import ConfigurationError
from rag_system.evaluation.dataset import EVAL_DIR, write_text_atomic
from rag_system.evaluation.manifest import RunManifest
from rag_system.evaluation.metrics import METRICS
from rag_system.evaluation.summary import RunSummary

BASELINES_DIR = EVAL_DIR / "baselines"
NOISE_DIR = EVAL_DIR / "noise"
REGRESSION_FILE = EVAL_DIR / "regression.yaml"
NOISE_FACTOR = 2.0  # a tolerance should be at least this many standard deviations
EPSILON = 1e-9
FAILING_BELOW = 0.5  # an item whose score falls from at least this to below it newly fails

# Metrics that are not in ``METRICS`` and are better when lower.
LOWER_IS_BETTER_EXTRA = ("p95_latency_ms", "tokens_per_query")


class Baseline(BaseModel):
    """A committed run: its manifest and its summary."""

    manifest: RunManifest
    summary: RunSummary


@dataclass(frozen=True)
class Tolerance:
    """How far a metric may move in the bad direction."""

    limit: float
    relative: bool = False

    def allows(self, delta: float, baseline: float, *, higher_is_better: bool) -> bool:
        """True when the move ``delta`` is within the limit (a good move always is)."""
        bad = -delta if higher_is_better else delta
        if bad <= EPSILON:
            return True
        allowed = abs(self.limit) * (abs(baseline) if self.relative else 1.0)
        return bad <= allowed + EPSILON


def parse_tolerance(value: str | float) -> Tolerance:
    """``-0.05``, ``0``, or ``'+30%'``; anything else is a configuration error."""
    try:
        if isinstance(value, str) and value.strip().endswith("%"):
            return Tolerance(float(value.strip().rstrip("%")) / 100, relative=True)
        return Tolerance(float(value))
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"tolerance {value!r} is not a number or a percentage") from exc


def load_tolerances(path: Path = REGRESSION_FILE) -> dict[str, Tolerance]:
    """The tolerances per metric; a name that is not a metric is an error."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigurationError(f"cannot read the tolerances in {path}: {exc}") from exc
    known = {*METRICS, *LOWER_IS_BETTER_EXTRA}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ConfigurationError(f"{path.name} names unknown metrics: {', '.join(unknown)}")
    return {name: parse_tolerance(value) for name, value in raw.items()}


def higher_is_better(metric: str) -> bool:
    """The direction of a metric."""
    return metric not in LOWER_IS_BETTER_EXTRA and METRICS[metric].higher_is_better


def metric_value(summary: RunSummary, metric: str) -> float | None:
    """A metric's value in a summary (the run average)."""
    if metric == "p95_latency_ms":
        return summary.latency_p95_ms
    if metric == "tokens_per_query":
        return summary.tokens_per_query
    value = summary.metrics.get(metric)
    return value.mean if value else None


def not_comparable(baseline: RunManifest, current: RunManifest) -> list[str]:
    """Why two runs cannot be compared (an empty list when they can)."""
    problems = []
    checks: list[tuple[str, Any, Any]] = [
        ("dataset", baseline.dataset, current.dataset),
        ("dataset content", baseline.dataset_fingerprint, current.dataset_fingerprint),
        ("split", baseline.split, current.split),
        (
            "embedding model",
            baseline.settings.get("embedding_model"),
            current.settings.get("embedding_model"),
        ),
        (
            "index schema",
            baseline.settings.get("postgres_schema", "default"),
            current.settings.get("postgres_schema", "default"),
        ),
        ("judge model", baseline.judge.model, current.judge.model),
        ("judge prompt", baseline.judge.prompt_fingerprint, current.judge.prompt_fingerprint),
    ]
    for name, before, after in checks:
        if before != after:
            problems.append(f"{name}: baseline {before}, now {after}")
    return problems


@dataclass(frozen=True)
class Violation:
    """A metric that moved further in the bad direction than its tolerance."""

    metric: str
    baseline: float
    current: float
    tolerance: str


@dataclass
class RegressionReport:
    """The outcome of a check."""

    violations: list[Violation] = field(default_factory=list)
    newly_failing: list[str] = field(default_factory=list)
    newly_passing: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when no metric violated its tolerance."""
        return not self.violations


def _describe(tolerance: Tolerance) -> str:
    return f"{tolerance.limit:+.0%}" if tolerance.relative else f"{tolerance.limit:+g}"


def changed_items(baseline: RunSummary, current: RunSummary) -> tuple[list[str], list[str]]:
    """Items whose behaviour score fell below, or rose to, the passing line since the baseline."""
    failing, passing = [], []
    for item_id, now in current.item_scores.items():
        before = baseline.item_scores.get(item_id, {}).get("behaviour_accuracy")
        after = now.get("behaviour_accuracy")
        if before is None or after is None:
            continue
        if before >= FAILING_BELOW > after:
            failing.append(item_id)
        elif after >= FAILING_BELOW > before:
            passing.append(item_id)
    return sorted(failing), sorted(passing)


def check_regression(
    baseline: RunSummary,
    current: RunSummary,
    tolerances: Mapping[str, Tolerance],
    noise: Mapping[str, float] | None = None,
) -> RegressionReport:
    """Compare ``current`` with ``baseline`` metric by metric."""
    report = RegressionReport()
    for metric, tolerance in tolerances.items():
        before, after = metric_value(baseline, metric), metric_value(current, metric)
        if before is None or after is None:
            continue
        if not tolerance.allows(after - before, before, higher_is_better=higher_is_better(metric)):
            report.violations.append(Violation(metric, before, after, _describe(tolerance)))
        std = (noise or {}).get(metric)
        if std is not None and not tolerance.relative and abs(tolerance.limit) < NOISE_FACTOR * std:
            report.warnings.append(
                f"{metric}: tolerance {_describe(tolerance)} is tighter than {NOISE_FACTOR:g} x "
                "the "
                f"measured noise ({std:.3f}); a pass or fail may be chance"
            )
    report.newly_failing, report.newly_passing = changed_items(baseline, current)
    return report


# ---- files --------------------------------------------------------------------------------


def baseline_path(profile: str, directory: Path = BASELINES_DIR) -> Path:
    """Where the baseline of ``profile`` lives."""
    return directory / f"{profile}.json"


def save_baseline(path: Path, baseline: Baseline) -> None:
    """Write the baseline as readable JSON."""
    write_text_atomic(path, baseline.model_dump_json(indent=2) + "\n")


def load_baseline(path: Path) -> Baseline:
    """Read a baseline; a missing file says how to make one."""
    if not path.is_file():
        raise ConfigurationError(f"no baseline at {path}; make one with `poe baseline`")
    return Baseline.model_validate_json(path.read_text(encoding="utf-8"))


def noise_of(summary: RunSummary) -> dict[str, float]:
    """The standard deviation per metric across repeats (metrics without one are left out)."""
    out = {name: v.std for name, v in summary.metrics.items() if v.std is not None}
    return out


def save_noise(path: Path, summary: RunSummary, manifest: RunManifest) -> None:
    """Store the noise floor of a repeated run."""
    payload = {
        "profile": manifest.profile,
        "dataset": manifest.dataset,
        "split": manifest.split,
        "repeats": summary.repeat,
        "items": summary.items,
        "std": {k: round(v, 5) for k, v in sorted(noise_of(summary).items())},
        "mean": {k: v.mean for k, v in sorted(summary.metrics.items()) if v.mean is not None},
    }
    write_text_atomic(path, json.dumps(payload, indent=2) + "\n")


def load_noise(profile: str, directory: Path = NOISE_DIR) -> dict[str, float]:
    """The stored noise floor of ``profile`` (empty when none was measured)."""
    path = directory / f"{profile}.json"
    if not path.is_file():
        return {}
    return {
        k: float(v) for k, v in json.loads(path.read_text(encoding="utf-8")).get("std", {}).items()
    }
