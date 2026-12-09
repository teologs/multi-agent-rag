"""The regression gate: tolerance rules, comparability, exit codes."""

import pytest

from rag_system.errors import ConfigurationError
from rag_system.evaluation.manifest import JudgeInfo
from rag_system.evaluation.regression import (
    Tolerance,
    check_regression,
    load_tolerances,
    noise_of,
    not_comparable,
    parse_tolerance,
)
from rag_system.evaluation.summary import MetricValue, RunSummary
from tests.unit.test_eval_summary import manifest


def summary(**values) -> RunSummary:
    stds = {k.removesuffix("_std"): v for k, v in values.items() if k.endswith("_std")}
    metrics = {
        k: MetricValue(mean=v, n=10, std=stds.get(k))
        for k, v in values.items()
        if not k.endswith("_std")
    }
    return RunSummary(
        items=10,
        records=10,
        repeat=1,
        errors=0,
        judge_errors=0,
        metrics=metrics,
        tokens_per_query=1000,
        latency_p95_ms=10000,
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (-0.05, Tolerance(-0.05)),
        ("+0.0", Tolerance(0.0)),
        ("+30%", Tolerance(0.3, relative=True)),
        ("30 %", Tolerance(0.3, relative=True)),
    ],
)
def test_tolerances_parse_numbers_and_percentages(raw, expected):
    assert parse_tolerance(raw) == expected


def test_a_tolerance_that_is_not_a_number_is_an_error():
    with pytest.raises(ConfigurationError):
        parse_tolerance("a lot")


@pytest.mark.parametrize(
    ("tolerance", "delta", "baseline", "higher", "allowed"),
    [
        (Tolerance(-0.05), -0.04, 0.8, True, True),  # drops a little: fine
        (Tolerance(-0.05), -0.06, 0.8, True, False),  # drops too much
        (Tolerance(-0.05), +0.20, 0.8, True, True),  # improving is always fine
        (Tolerance(0.0), +0.0, 0.0, False, True),  # none allowed, none seen
        (Tolerance(0.0), +0.01, 0.0, False, False),  # a single leak is a failure
        (Tolerance(0.3, relative=True), 2000, 10000, False, True),  # +20% of 10 s
        (Tolerance(0.3, relative=True), 4000, 10000, False, False),  # +40%
        (Tolerance(0.3, relative=True), -5000, 10000, False, True),  # faster
    ],
)
def test_the_tolerance_rules(tolerance, delta, baseline, higher, allowed):
    assert tolerance.allows(delta, baseline, higher_is_better=higher) is allowed


def test_violations_name_the_metric_and_the_direction_comes_from_the_metric():
    tolerances = {
        "fact_recall": Tolerance(-0.05),
        "unanswerable_leak_rate": Tolerance(0.0),
        "p95_latency_ms": Tolerance(0.3, True),
    }
    before = summary(fact_recall=0.7, unanswerable_leak_rate=0.0)
    now = summary(fact_recall=0.6, unanswerable_leak_rate=0.1)
    report = check_regression(before, now, tolerances)
    assert not report.ok
    assert {v.metric for v in report.violations} == {"fact_recall", "unanswerable_leak_rate"}
    assert check_regression(before, before, tolerances).ok


def test_a_tolerance_tighter_than_twice_the_noise_gets_a_warning():
    before = summary(fact_recall=0.7)
    report = check_regression(
        before, before, {"fact_recall": Tolerance(-0.05)}, {"fact_recall": 0.04}
    )
    assert report.ok
    assert "tighter than 2 x the measured noise" in report.warnings[0]
    assert not check_regression(
        before, before, {"fact_recall": Tolerance(-0.05)}, {"fact_recall": 0.01}
    ).warnings


def test_newly_failing_and_passing_items_are_listed():
    def with_items(scores):
        s = summary(fact_recall=0.5)
        s.item_scores = {k: {"behaviour_accuracy": v} for k, v in scores.items()}
        return s

    report = check_regression(
        with_items({"a": 1.0, "b": 0.0, "c": 1.0}), with_items({"a": 0.0, "b": 1.0, "c": 1.0}), {}
    )
    assert report.newly_failing == ["a"]
    assert report.newly_passing == ["b"]


def test_runs_of_other_data_judges_or_embeddings_are_not_comparable():
    base = manifest()
    assert not_comparable(base, manifest()) == []
    assert len(not_comparable(base, manifest(dataset_fingerprint="zzz"))) == 1
    assert len(not_comparable(base, manifest(split="test"))) == 1
    assert len(not_comparable(base, manifest(settings={"embedding_model": "other"}))) == 1
    other_judge = manifest(judge=JudgeInfo(model="j2", effort="low", prompt_fingerprint="p"))
    assert "judge model" in not_comparable(base, other_judge)[0]


def test_the_noise_is_the_standard_deviation_across_repeats():
    assert noise_of(summary(fact_recall=0.5, fact_recall_std=0.02)) == {"fact_recall": 0.02}


def test_the_shipped_tolerances_load_and_name_only_real_metrics(tmp_path):
    assert "unanswerable_leak_rate" in load_tolerances()
    bad = tmp_path / "r.yaml"
    bad.write_text("not_a_metric: -0.1\n")
    with pytest.raises(ConfigurationError, match="unknown metrics"):
        load_tolerances(bad)
