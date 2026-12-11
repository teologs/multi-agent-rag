"""The recorder: plan, estimate, bounded runs, merging into the file, stability, notebook modes."""

import itertools
import json
from collections.abc import Iterator

import httpx2
import openai
import pytest

from rag_system.errors import ConfigurationError
from rag_system.evaluation.costs import PriceTable
from rag_system.evaluation.strategy_demo import (
    COST_LIMIT_USD,
    Job,
    MatrixRequest,
    RecorderConfig,
    Stability,
    StrategyRecorder,
    VideoCheck,
    check_budget,
    describe_plan,
    describe_stability,
    estimate_jobs,
    notebook_record,
    plan_jobs,
    record_strategies,
    record_video_check,
    select_presets,
    select_questions,
    stability,
)
from rag_system.schemas import QueryResponse
from rag_system.strategy_record import DEFAULT_PRESETS, Cell, load_record
from tests.strategy_fakes import (
    FakeResponder,
    make_conflict,
    make_demo_response,
    make_question,
)
from tests.unit.test_config import make as make_settings

PRICES = PriceTable.model_validate(
    {
        "as_of": "2026-12-09",
        "models": {
            "primary-model": {"input": 0.2, "output": 1.0},
            "fallback-model": {"input": 0.1, "output": 0.5},
            "gpt-5.4-nano": {"input": 0.2, "output": 1.25},
        },
    }
)
SETTINGS = make_settings()
Q1, Q2 = make_question("q1"), make_question("q2")
GAP = make_question(
    "gap", expected_behaviour="out_of_scope", expected_domains=[], expected_doc_ids=[]
)
NO_LOG: list[str] = []


def say(line: str) -> None:
    NO_LOG.append(line)


def counter_clock():
    ticks = itertools.count(10)
    return lambda: f"2026-12-{next(ticks)}T10:00:00+00:00"


# ---- the plan ---------------------------------------------------------------------------------


def test_questions_are_selected_by_id_in_file_order_and_unknown_ids_are_refused():
    assert select_questions([Q1, Q2], None) == [Q1, Q2]
    assert select_questions([Q1, Q2], ["q2", "q1"]) == [Q1, Q2]
    with pytest.raises(ConfigurationError, match="unknown question nope; valid questions: q1, q2"):
        select_questions([Q1, Q2], ["nope"])


def test_presets_default_to_the_eight_drop_duplicates_and_refuse_unknown_names():
    assert select_presets(None) == list(DEFAULT_PRESETS)
    assert select_presets(["hyde", "graded", "hyde"]) == ["hyde", "graded"]
    with pytest.raises(
        ConfigurationError, match="unknown preset 'nope'; valid presets: naive_2step"
    ):
        select_presets(["nope"])


def test_the_plan_is_every_question_under_every_preset_repeated():
    jobs = plan_jobs([Q1, Q2], ["graded", "hyde"], repeat=2)
    assert len(jobs) == 8
    assert [j.label for j in jobs[:3]] == ["graded/q1", "graded/q1#2", "hyde/q1"]
    assert {j.question.id for j in jobs[:4]} == {"q1"}


def test_the_estimate_counts_dearer_presets_more_and_a_refusal_hardly_at_all():
    def usd(preset, question=Q1, n=100):
        return estimate_jobs([Job(question, preset)] * n, SETTINGS, PRICES).usd

    assert usd("naive_2step") < usd("graded") < usd("rerank") < usd("full")
    assert usd("graded", GAP) < usd("naive_2step") / 3
    assert usd("unlisted-preset") == usd("graded")  # an unknown name counts as a plain run


def test_the_estimate_of_the_default_plan_is_under_the_limit_at_these_prices():
    jobs = plan_jobs([Q1] * 8, list(DEFAULT_PRESETS))
    assert estimate_jobs(jobs, SETTINGS, PRICES).usd < COST_LIMIT_USD


def test_a_plan_over_the_limit_needs_yes():
    expensive = PriceTable.model_validate(
        {
            "as_of": "x",
            "models": {
                m: {"input": 200.0, "output": 200.0} for m in ("primary-model", "fallback-model")
            },
        }
    )
    estimate = estimate_jobs(plan_jobs([Q1], ["graded"]), SETTINGS, expensive)
    assert estimate.usd > COST_LIMIT_USD
    with pytest.raises(ConfigurationError, match=r"over \$1.00.*--yes"):
        check_budget(estimate, yes=False)
    check_budget(estimate, yes=True)
    check_budget(estimate_jobs(plan_jobs([Q1], ["graded"]), SETTINGS, PRICES), yes=False)


def test_the_plan_is_described_with_its_estimate():
    jobs = plan_jobs([Q1, Q2], ["graded", "hyde"])
    text = describe_plan(jobs, estimate_jobs(jobs, SETTINGS, PRICES))
    assert "4 runs: 2 questions (q1, q2) x 2 presets (graded, hyde)" in text
    assert "an upper bound" in text


# ---- running ----------------------------------------------------------------------------------


def rate_limited() -> openai.RateLimitError:
    request = httpx2.Request("POST", "http://openai.invalid")
    return openai.RateLimitError(
        "slow down", response=httpx2.Response(429, request=request), body=None
    )


def recorder(responder, **config):
    return StrategyRecorder(
        responder,
        PRICES,
        RecorderConfig(rate_limit_wait_s=0, **config),
        clock=counter_clock(),
        say=say,
    )


async def test_runs_are_bounded_by_the_concurrency_and_every_cell_reaches_the_callback():
    responder = FakeResponder(delay=0.01)
    seen: list[Cell] = []
    cells = await recorder(responder, concurrency=2).run(
        plan_jobs([Q1, Q2], ["graded", "hyde", "rerank"]), seen.append
    )
    assert responder.max_running == 2
    assert len(cells) == len(seen) == 6
    assert {c.status for c in cells} == {"ok"}
    assert {preset for _, preset in responder.calls} == {"graded", "hyde", "rerank"}


async def test_a_cell_has_its_cost_from_the_price_table_and_names_an_unpriced_model():
    responder = FakeResponder(
        lambda question, preset: make_demo_response(models={"gpt-5.4-nano-2026": 2, "mystery": 1})
    )
    [cell] = await recorder(responder).run([Job(Q1, "graded")])
    assert cell.cost_usd == pytest.approx((1000 * 0.2 + 200 * 1.25) / 1_000_000)
    assert cell.unpriced_models == ["mystery"]
    assert cell.recorded_at.startswith("2026-12-10")


async def test_a_failing_run_becomes_an_error_cell_and_the_others_finish():
    def answer(question, preset):
        return RuntimeError("boom") if preset == "hyde" else make_demo_response()

    cells = await recorder(FakeResponder(answer)).run(plan_jobs([Q1], ["graded", "hyde"]))
    by_preset = {c.preset: c for c in cells}
    assert by_preset["graded"].status == "ok"
    assert (by_preset["hyde"].status, by_preset["hyde"].error) == ("error", "RuntimeError: boom")


async def test_a_run_over_its_time_limit_is_an_error_cell():
    [cell] = await recorder(FakeResponder(delay=1), timeout_s=0.01).run([Job(Q1, "graded")])
    assert (cell.status, cell.error) == ("error", "timeout after 0.01 s")


async def test_a_rate_limit_is_retried_once_then_recorded():
    attempts: Iterator[QueryResponse | Exception] = iter([rate_limited(), make_demo_response()])
    [cell] = await recorder(FakeResponder(lambda *_: next(attempts))).run([Job(Q1, "graded")])
    assert cell.status == "ok"
    [cell] = await recorder(FakeResponder(lambda *_: rate_limited())).run([Job(Q1, "graded")])
    assert cell.status == "error"
    assert (cell.error or "").startswith("RateLimitError")


async def test_a_run_that_never_reached_a_model_is_a_broken_cell():
    responder = FakeResponder(lambda *_: make_demo_response(models={}))
    [cell] = await recorder(responder).run([Job(Q1, "graded")])
    assert (cell.status, cell.checks) == ("broken", None)


async def test_the_recording_stops_when_most_runs_never_reach_a_model():
    responder = FakeResponder(lambda *_: make_demo_response(models={}))
    kept: list[Cell] = []
    with pytest.raises(ConfigurationError, match="provider is failing"):
        await recorder(responder, concurrency=1).run(
            plan_jobs([Q1], ["graded"], repeat=30), kept.append
        )
    assert 10 <= len(kept) < 30  # stopped soon after the tenth, what finished was handed over


# ---- the strategies recording -----------------------------------------------------------------


def request(questions, presets, **changes):
    return MatrixRequest(questions, presets, RecorderConfig(), all_questions=[Q1, Q2], **changes)


async def test_a_recording_writes_the_file_and_a_subset_rerun_replaces_only_its_cells(tmp_path):
    path = tmp_path / "strategies.json"
    clock = counter_clock()
    first = await record_strategies(
        FakeResponder(),
        SETTINGS,
        request([Q1, Q2], ["graded", "hyde"]),
        path=path,
        prices=PRICES,
        clock=clock,
        say=say,
    )
    assert len(first.cells) == 4
    assert load_record(path) == first

    answers = FakeResponder(lambda question, preset: make_demo_response(answer="second"))
    second = await record_strategies(
        answers,
        SETTINGS,
        request([Q1], ["hyde"]),
        path=path,
        prices=PRICES,
        clock=clock,
        say=say,
    )
    assert answers.calls == [(Q1.question, "hyde")]
    assert [(c.question_id, c.preset) for c in second.cells] == [
        ("q1", "graded"),
        ("q1", "hyde"),
        ("q2", "graded"),
        ("q2", "hyde"),
    ]
    rerun, untouched = second.cell("hyde", "q1"), second.cell("graded", "q1")
    assert rerun is not None
    assert untouched is not None
    assert rerun.answer == "second"
    assert rerun.recorded_at > untouched.recorded_at  # its own, newer timestamp
    assert untouched == first.cell("graded", "q1")
    assert load_record(path) == second


async def test_a_failed_rerun_keeps_the_earlier_recording_and_says_so(tmp_path):
    path = tmp_path / "strategies.json"
    await record_strategies(
        FakeResponder(), SETTINGS, request([Q1], ["graded"]), path=path, prices=PRICES, say=say
    )
    lines: list[str] = []
    record = await record_strategies(
        FakeResponder(lambda *_: RuntimeError("down")),
        SETTINGS,
        request([Q1], ["graded"]),
        path=path,
        prices=PRICES,
        say=lines.append,
    )
    cell = record.cell("graded", "q1")
    assert cell is not None
    assert cell.status == "ok"
    assert any("did not finish" in line for line in lines)


async def test_changed_settings_are_reported_when_cells_are_merged(tmp_path):
    path = tmp_path / "strategies.json"
    await record_strategies(
        FakeResponder(), SETTINGS, request([Q1], ["graded"]), path=path, prices=PRICES, say=say
    )
    lines: list[str] = []
    await record_strategies(
        FakeResponder(),
        make_settings(conf_high=0.9),
        request([Q2], ["graded"]),
        path=path,
        prices=PRICES,
        say=lines.append,
    )
    assert any("recorded with other settings" in line and "conf_high" in line for line in lines)


async def test_an_expensive_plan_stops_before_any_call_unless_confirmed(tmp_path):
    expensive = PriceTable.model_validate(
        {
            "as_of": "x",
            "models": {
                m: {"input": 200.0, "output": 200.0} for m in ("primary-model", "fallback-model")
            },
        }
    )
    responder = FakeResponder()
    with pytest.raises(ConfigurationError, match="--yes"):
        await record_strategies(
            responder,
            SETTINGS,
            request([Q1], ["graded"]),
            path=tmp_path / "r.json",
            prices=expensive,
            say=say,
        )
    assert responder.calls == []
    record = await record_strategies(
        responder,
        SETTINGS,
        request([Q1], ["graded"], yes=True),
        path=tmp_path / "r.json",
        prices=expensive,
        say=say,
    )
    assert len(record.cells) == 1


async def test_the_record_holds_no_secret(tmp_path):
    path = tmp_path / "strategies.json"
    await record_strategies(
        FakeResponder(), SETTINGS, request([Q1], ["graded"]), path=path, prices=PRICES, say=say
    )
    text = path.read_text()
    assert "sk-test" not in text
    assert "postgresql" not in text
    assert "api_key" not in text


# ---- the stability check ----------------------------------------------------------------------

CONFLICT = make_question(
    "conflict",
    expected_behaviour="conflict",
    expected_domains=["technical", "compliance"],
    expected_doc_ids=["WIKI", "POLICY"],
    expected_winner_doc_id="POLICY",
)


def alternating_conflict_answer():
    """A responder whose odd runs report the conflict and whose even runs do not."""
    runs = itertools.count(1)

    def answer(question, preset):
        reported = next(runs) % 2 == 1
        return make_demo_response(
            domains=("compliance", "technical"),
            cited=("POLICY", "WIKI"),
            conflicts=[make_conflict(1, 2)] if reported else [],
            level="high" if reported else "medium",
        )

    return answer


async def test_the_stability_check_counts_what_every_run_showed(tmp_path):
    path = tmp_path / "video.json"
    check = await record_video_check(
        FakeResponder(alternating_conflict_answer()),
        SETTINGS,
        [CONFLICT],
        repeat=4,
        path=path,
        prices=PRICES,
        clock=counter_clock(),
        say=say,
    )
    [row] = check.summary
    assert (row.runs, row.failed, row.parallel, row.cited) == (4, 0, 4, 4)
    assert (row.conflict_reported, row.winner_ok, row.routing_exact) == (2, 2, 4)
    assert row.confidence == {"high": 2, "medium": 2}
    assert not row.steady(expect_conflict=True)
    assert row.steady(expect_conflict=False)
    stored = VideoCheck.model_validate(json.loads(path.read_text()))
    assert [r.repeat for r in stored.runs] == [0, 1, 2, 3]
    assert stored.preset == "graded"


def test_a_question_is_steady_only_when_every_run_shows_what_the_video_needs():
    assert make_cell_row(0).steady(expect_conflict=True)
    assert not make_cell_row(0, failed=1).steady(expect_conflict=True)
    assert not make_cell_row(0, parallel=2).steady(expect_conflict=False)
    assert not make_cell_row(0, cited=2).steady(expect_conflict=False)
    assert not make_cell_row(0, routing_exact=2).steady(expect_conflict=False)
    assert not make_cell_row(0, winner_ok=2).steady(expect_conflict=True)


def make_cell_row(_n, **changes):
    fields = {
        "question_id": "q",
        "runs": 3,
        "failed": 0,
        "routing_exact": 3,
        "parallel": 3,
        "cited": 3,
        "conflict_reported": 3,
        "winner_ok": 3,
        "docs_ok": 3,
    }
    return Stability.model_validate(fields | changes)


def test_the_stability_table_has_a_line_per_question():
    summary = [make_cell_row(0), make_cell_row(0, question_id="vague", winner_ok=None, failed=1)]
    questions = [make_question("q"), make_question("vague")]
    text = describe_stability(questions, summary)
    lines = text.splitlines()
    assert lines[0].split() == [
        "question",
        "runs",
        "routing",
        "parallel",
        "cited",
        "conflict",
        "winner",
        "confidence",
        "steady",
    ]
    assert lines[1].split()[:3] == ["q", "3", "3/3"]
    assert lines[1].split()[-1] == "yes"
    assert lines[2].split()[-1] == "no"


def test_a_question_without_runs_is_left_out_of_the_stability_summary():
    assert stability([Q1, Q2], []) == []


async def test_a_repeat_below_one_is_refused():
    with pytest.raises(ConfigurationError, match="at least 1"):
        await record_video_check(
            FakeResponder(), SETTINGS, [Q1], repeat=0, path=None, prices=PRICES
        )


# ---- the notebook's entry point ---------------------------------------------------------------


def never_built():
    raise AssertionError("the recorded mode must not build an orchestrator")


async def test_the_default_mode_reads_the_recorded_file_and_builds_no_orchestrator(tmp_path):
    assert (
        await notebook_record("recorded", SETTINGS, never_built, path=tmp_path / "none.json")
        is None
    )
    path = tmp_path / "r.json"
    stored = await record_strategies(
        FakeResponder(), SETTINGS, request([Q1], ["graded"]), path=path, prices=PRICES, say=say
    )
    assert await notebook_record("recorded", SETTINGS, never_built, path=path) == stored


async def test_an_unknown_mode_is_refused():
    with pytest.raises(ConfigurationError, match="DEMO_STRATEGIES must be one of"):
        await notebook_record("fast", SETTINGS, FakeResponder)


@pytest.mark.parametrize(
    ("mode", "presets"),
    [("quick", {"naive_2step", "graded", "full"}), ("live", set(DEFAULT_PRESETS))],
)
async def test_live_modes_run_the_questions_and_never_write_the_recorded_file(
    mode, presets, tmp_path, monkeypatch
):
    monkeypatch.setattr("rag_system.evaluation.strategy_demo.load_prices", lambda: PRICES)
    monkeypatch.setattr("rag_system.evaluation.strategy_demo.load_questions", lambda: [Q1, GAP])
    recorded = tmp_path / "strategies.json"
    responder = FakeResponder()
    record = await notebook_record(mode, SETTINGS, lambda: responder, path=recorded, say=say)
    assert record is not None
    assert {p for _, p in responder.calls} == presets
    assert len(record.cells) == 2 * len(presets)
    assert not recorded.exists()
