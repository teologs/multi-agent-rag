"""Aggregation, the report and the comparison."""

import pytest

from rag_system.evaluation.costs import PriceTable
from rag_system.evaluation.llm_calls import CallStats
from rag_system.evaluation.manifest import JudgeInfo, RunManifest
from rag_system.evaluation.report import RunView, render_comparison, render_report
from rag_system.evaluation.results import RunUsage, error_record, is_broken
from rag_system.evaluation.summary import mean_of, percentile, summarize
from rag_system.usage import ModelTokens
from tests.eval_run_fakes import judged, make_item, make_record, no_evidence_item

PRICES = PriceTable.model_validate(
    {"as_of": "2026-01-01", "models": {"nano": {"input": 1.0, "output": 2.0}}}
)


def usage(model="nano"):
    return RunUsage(
        calls=4,
        input_tokens=1000,
        output_tokens=100,
        by_model={model: ModelTokens(input_tokens=1000, output_tokens=100)},
    )


def test_means_skip_missing_values_instead_of_counting_zero():
    assert mean_of([1.0, None, 0.0]) == (0.5, 2)
    assert mean_of([None]) == (None, 0)


def test_percentiles_are_nearest_rank():
    values = [float(n) for n in range(1, 101)]
    assert percentile(values, 0.5) == 50
    assert percentile(values, 0.95) == 95
    assert percentile([], 0.5) is None
    assert percentile([7.0], 0.95) == 7.0


def test_an_empty_stratum_is_left_out_and_a_metric_with_no_values_is_none_not_nan():
    items = [make_item("a")]
    records = [make_record("a", judge=judged("present", "present"), usage=usage())]
    summary = summarize(items, records, prices=PRICES)
    assert set(summary.strata["behaviour"]) == {"answer"}  # no empty "no_evidence" stratum
    assert summary.metrics["unanswerable_leak_rate"].mean is None
    assert summary.metrics["unanswerable_leak_rate"].n == 0


def test_judge_errors_are_counted_and_excluded_from_the_answer_averages():
    items = [make_item("a"), make_item("b")]
    records = [
        make_record("a", judge=judged("present", "missing"), usage=usage()),
        make_record("b", judge_error="boom", usage=usage()),
    ]
    summary = summarize(items, records, prices=PRICES)
    assert summary.judge_errors == 1
    assert summary.metrics["fact_recall"].n == 1
    assert summary.metrics["fact_recall"].mean == 0.5


def test_error_records_count_as_failed_behaviour_and_in_the_error_rate():
    items = [make_item("a"), make_item("b")]
    records = [
        make_record("a", judge=judged("present", "present")),
        error_record("b", 0, "timeout"),
    ]
    summary = summarize(items, records, prices=PRICES)
    assert summary.errors == 1
    assert summary.metrics["behaviour_accuracy"].mean == 0.5
    assert summary.metrics["error_rate"].mean == 0.5


def test_tokens_cost_and_latency_per_question():
    items = [make_item("a"), make_item("b")]
    records = [
        make_record("a", usage=usage(), latency_ms=1000),
        make_record("b", usage=usage(), latency_ms=3000),
    ]
    stats = CallStats(calls=2, input_tokens=1_000_000, output_tokens=0)
    summary = summarize(items, records, prices=PRICES, judge_stats=stats, judge_model="nano")
    assert summary.calls_per_query == 4
    assert summary.tokens_per_query == 1100
    assert summary.cost_per_query_usd == pytest.approx((1000 * 1 + 100 * 2) / 1e6)
    assert summary.judge.cost_usd == pytest.approx(1.0)
    assert summary.latency_p95_ms == 3000


def test_repeats_give_the_standard_deviation_across_the_repeats():
    items = [make_item("a"), make_item("b")]
    records = [
        make_record("a", rep=0), make_record("b", rep=0),
        make_record("a", rep=1, citations=[], answer="No."), make_record("b", rep=1),
    ]  # fmt: skip
    summary = summarize(items, records, prices=PRICES, repeat=2)
    behaviour = summary.metrics["behaviour_accuracy"]
    assert behaviour.mean == 0.75
    assert behaviour.std == pytest.approx(0.3535, abs=1e-3)  # repeat means 1.0 and 0.5
    assert summarize(items, records[:2], prices=PRICES).metrics["behaviour_accuracy"].std is None


def manifest(profile="p", **changes):
    fields = {
        "dataset": "provisional:r2", "dataset_fingerprint": "abc", "provisional": True,
        "split": "dev", "items": 2, "repeat": 1, "profile": profile, "overrides": {},
        "profile_fingerprint": "f", "code_version": "abc123", "prompt_fingerprints": {},
        "models": {"classifier": "m"}, "settings": {"embedding_model": "e"},
        "judge": JudgeInfo(model="j", effort="low", prompt_fingerprint="p"),
        "prices_as_of": "2026-01-01", "concurrency": 4, "started": "now",
    }  # fmt: skip
    return RunManifest.model_validate(fields | changes)


def view(profile, records, items):
    return RunView(manifest(profile), summarize(items, records, prices=PRICES))


def test_the_report_leads_with_the_caveats_and_lists_the_worst_items():
    items = [make_item("good"), make_item("bad")]
    records = [
        make_record("good", judge=judged("present", "present"), usage=usage()),
        make_record("bad", citations=[], answer="No.", usage=usage()),
    ]
    text = render_report(manifest(), summarize(items, records, prices=PRICES), items, records)
    assert text.startswith("# Evaluation: p on provisional:r2 (dev)")
    assert "**PROVISIONAL: the questions are not reviewed or frozen**" in text
    assert "**judge not validated" in text
    assert text.index("### bad") < text.index("### good")
    assert "| Behaviour: as expected | 50% (n=2) |" in text


def test_the_comparison_marks_a_delta_only_beyond_the_noise():
    items = [make_item("a"), make_item("b")]
    ok = [make_record("a", usage=usage()), make_record("b", usage=usage())]
    worse = [
        make_record("a", usage=usage()),
        make_record("b", citations=[], answer="No.", usage=usage()),
    ]
    runs = [view("one", ok, items), view("two", worse, items)]
    quiet = render_comparison(runs, {"behaviour_accuracy": 0.4})
    loud = render_comparison(runs, {"behaviour_accuracy": 0.05})
    unknown = render_comparison(runs, {})
    assert "-50 pts (within noise)" in quiet
    assert "-50 pts **worse**" in loud
    assert "-50 pts (noise unknown)" in unknown
    assert "newly failing ['b']" in loud
    assert "| type | items | one | two |" in loud


def test_the_comparison_lists_every_profile_in_one_table():
    items = [make_item("a"), no_evidence_item("gap")]
    records = [make_record("a", usage=usage())]
    text = render_comparison([view("one", records, items), view("two", records, items)], {})
    assert "|  | one | two |" in text
    assert "Cost per 1,000 questions" in text


def test_runs_that_never_reached_a_model_make_the_summary_invalid_and_say_so_loudly():
    items = [make_item("a"), make_item("b")]
    records = [make_record("a", usage=usage()), make_record("b", classification_fallback=True)]
    assert [is_broken(r) for r in records] == [False, True]
    assert not is_broken(error_record("a", 0, "timeout"))  # an error record is its own category
    summary = summarize(items, records, prices=PRICES)
    assert summary.broken_runs == 1
    report = render_report(manifest(), summary, items, records)
    assert "INVALID: 1 of 2 runs never reached a model" in report
    assert "INVALID" in render_comparison([RunView(manifest(), summary)], {})
