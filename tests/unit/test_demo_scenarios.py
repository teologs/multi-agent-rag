"""The scenario runner: every catalogue row has a check, and the offline checks pass."""

import logging
from contextlib import asynccontextmanager
from datetime import date
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from rag_system import demo_scenarios
from rag_system.config import Settings
from rag_system.demo_scenarios import (
    ScenarioResult,
    ScenarioSpec,
    groups,
    load_catalogue,
    results_table,
    run_record,
    run_scenario,
    run_scenarios,
    show_summary,
    summary_table,
)
from rag_system.demo_state import DemoSession
from rag_system.scenario_checks import (
    CHECKS,
    KNOWN_LIMITATIONS,
    Outcome,
    ScenarioContext,
    input_checks,
)
from rag_system.scenario_checks.base import CAREFUL, WEATHER_KEY, check

SPEC = ScenarioSpec("S99", "Test group", "a scenario", "it works", "live")


def context(settings: Settings | None = None) -> ScenarioContext:
    """A context without a database or models: enough for checks that only run code."""
    fake = settings or Settings(_env_file=None, openai_api_key=SecretStr("sk-test-key-not-real"))
    return ScenarioContext(
        settings=fake,
        session=DemoSession(None, "gpt-5-nano", 1000),  # type: ignore[arg-type]
        store=None,  # type: ignore[arg-type]
        connections=None,  # type: ignore[arg-type]
        service=None,  # type: ignore[arg-type]
        learning=None,  # type: ignore[arg-type]
    )


@pytest.fixture
def temporary_checks():
    added: list[str] = []

    def add(scenario_id: str, fn, **declared) -> None:
        check(scenario_id, **declared)(fn)
        added.append(scenario_id)

    yield add
    for scenario_id in added:
        del CHECKS[scenario_id]
        KNOWN_LIMITATIONS.pop(scenario_id, None)


def test_every_catalogue_scenario_has_a_check_and_every_check_a_scenario():
    ids = [spec.id for spec in load_catalogue()]
    assert set(ids) == set(CHECKS)
    assert len(ids) == len(set(ids))


def test_the_catalogue_is_parsed_with_its_groups_and_modes():
    specs = load_catalogue()
    assert len(specs) >= 58
    assert groups() == [
        "Input validation",
        "Failures and degradation",
        "Retrieval and answer guards",
        "Conflicts and confidence",
        "Knowledge updates",
        "Security",
    ]
    assert {s.demo for s in specs} <= {"live", "override", "http", "simulated"}


def test_the_checks_of_one_scenario_cannot_be_registered_twice():
    with pytest.raises(ValueError, match="two checks for S01"):
        check("S01")(lambda ctx: None)  # type: ignore[arg-type,return-value]


async def test_a_passing_check_is_a_pass_with_what_it_saw(temporary_checks):
    async def passes(ctx):
        return Outcome(True, "all fine")

    temporary_checks("S99", passes)
    result = await run_scenario(context(), SPEC)
    assert (result.verdict, result.actual) == ("PASS", "all fine")


async def test_a_failing_check_is_a_fail(temporary_checks):
    async def fails(ctx):
        return Outcome(False, "got 500")

    temporary_checks("S99", fails)
    assert (await run_scenario(context(), SPEC)).verdict == "FAIL"


async def test_a_failing_check_with_a_known_limitation_is_known_with_its_reason(temporary_checks):
    async def fails(ctx):
        return Outcome(False, "conflicts reported: 1")

    temporary_checks("S99", fails, known_limitation="the cheapest model is generous")
    result = await run_scenario(context(), SPEC)
    assert result.verdict == "KNOWN"
    assert not result.passed
    assert "conflicts reported: 1" in result.shown
    assert "known limitation: the cheapest model is generous" in result.shown


async def test_a_passing_check_with_a_known_limitation_is_a_plain_pass(temporary_checks):
    async def passes(ctx):
        return Outcome(True, "no conflicts")

    temporary_checks("S99", passes, known_limitation="the cheapest model is generous")
    result = await run_scenario(context(), SPEC)
    assert (result.verdict, result.shown) == ("PASS", "no conflicts")


async def test_a_known_limitation_does_not_excuse_a_check_that_raises(temporary_checks):
    async def raises(ctx):
        raise RuntimeError("boom")

    temporary_checks("S99", raises, known_limitation="the cheapest model is generous")
    assert (await run_scenario(context(), SPEC)).verdict == "FAIL"


def test_only_the_scope_trap_declares_a_known_limitation():
    assert set(KNOWN_LIMITATIONS) == {"S38"}


async def test_a_check_that_raises_is_a_fail_naming_the_exception(temporary_checks):
    async def raises(ctx):
        raise RuntimeError("boom")

    temporary_checks("S99", raises)
    result = await run_scenario(context(), SPEC)
    assert result.verdict == "FAIL"
    assert "RuntimeError: boom" in result.actual


async def test_a_scenario_without_a_check_is_a_fail_not_a_skip():
    result = await run_scenario(context(), ScenarioSpec("S98", "g", "s", "e", "live"))
    assert result.verdict == "FAIL"
    assert "no check" in result.actual


async def test_results_are_collected_for_the_summary(temporary_checks):
    async def passes(ctx):
        return Outcome(True, "ok")

    temporary_checks("S99", passes)
    ctx = context()
    await run_scenario(ctx, SPEC)
    table = summary_table(ctx)
    assert "NOT RUN" in table  # the other scenarios have not been run
    assert table.count("PASS") == 0  # S99 is not in the catalogue, so it is not listed


def test_the_results_table_shows_the_verdict_and_escapes_text():
    spec = ScenarioSpec("S01", "Input validation", "an <empty> question", "422", "http")
    html = results_table([ScenarioResult(spec, False, "got <b>200</b>", 0.1)])
    assert "<td>FAIL</td>" in html
    assert "&lt;empty&gt;" in html
    assert "<b>" not in html


def test_the_results_table_shows_known_with_the_reason():
    result = ScenarioResult(SPEC, False, "conflicts reported: 1", 0.1, "a model limit")
    html = results_table([result])
    assert "<td>KNOWN</td>" in html
    assert "conflicts reported: 1 (known limitation: a model limit)" in html


async def test_asking_for_an_unknown_group_is_an_error():
    with pytest.raises(ValueError, match="no scenario matches"):
        await run_scenarios(context(), group="Nonexistent group")


def test_the_summary_counts_what_ran(monkeypatch):
    ctx = context()
    specs = load_catalogue()
    ctx.cache["scenario-results"] = {
        specs[0].id: ScenarioResult(specs[0], True, "ok", 0.0),
        specs[1].id: ScenarioResult(specs[1], False, "bad", 0.0),
    }
    shown: list[object] = []
    monkeypatch.setattr(demo_scenarios, "display", shown.append)
    show_summary(ctx)
    total = len(specs)
    assert f"**1 of {total} scenarios PASS**, 1 FAIL, {total - 2} not run." in str(
        shown[-1].data  # type: ignore[attr-defined]
    )


def test_the_summary_counts_a_known_limitation_apart_from_passes_and_failures(monkeypatch):
    ctx = context()
    specs = load_catalogue()
    ctx.cache["scenario-results"] = {
        specs[0].id: ScenarioResult(specs[0], True, "ok", 0.0),
        specs[1].id: ScenarioResult(specs[1], False, "bad", 0.0, "a model limit"),
    }
    shown: list[object] = []
    monkeypatch.setattr(demo_scenarios, "display", shown.append)
    show_summary(ctx)
    total = len(specs)
    line = str(shown[-1].data)  # type: ignore[attr-defined]
    assert f"**1 of {total} scenarios PASS**, 1 KNOWN (a declared limitation), 0 FAIL," in line
    assert "<td>KNOWN</td>" in str(shown[0].data)  # type: ignore[attr-defined]


# Checks that run the production code with scripted models or plain functions: no network.
OFFLINE = [
    "S13", "S19", "S20", "S21", "S22", "S23", "S24", "S27", "S30", "S34", "S35", "S37", "S40",
    "S41", "S53", "S54", "S56", "S58",
]  # fmt: skip


@pytest.mark.parametrize("scenario_id", OFFLINE)
async def test_the_offline_checks_pass(scenario_id):
    outcome = await CHECKS[scenario_id](context())
    assert outcome.passed, outcome.actual


async def test_s58_does_not_print_the_warning_it_checks_for(capsys):
    root_output = logging.StreamHandler()  # what the application's startup puts on the root logger
    logging.root.addHandler(root_output)
    try:
        outcome = await CHECKS["S58"](context())
    finally:
        logging.root.removeHandler(root_output)
    assert outcome.passed, outcome.actual
    assert "ADMIN_API_KEY" not in capsys.readouterr().err
    assert logging.getLogger("rag_system.api.routes_documents").propagate is True


def test_the_run_record_names_the_date_the_models_the_effort_the_time_and_the_tokens():
    settings = Settings(
        _env_file=None,
        llm_primary_model="gpt-5-nano",
        llm_reasoning_effort="minimal",
        llm_reasoning_effort_by_role={"synthesis": "low"},
        llm_conflict_model="gpt-5.4-nano",
    )
    session = DemoSession(None, "gpt-5-nano", 1000)  # type: ignore[arg-type]
    session.input_tokens, session.output_tokens, session.reasoning_tokens = 100, 50, 20
    record = run_record(settings, session, today=date(2026, 12, 9))
    assert "- date: 2026-12-09" in record
    assert "conflict=gpt-5.4-nano" in record
    assert "synthesis=low" in record
    assert "classifier=minimal" in record
    assert "- total time:" in record
    assert "100 input + 50 output (20 reasoning)" in record


class AskRecorder:
    """Stands in for ``ScenarioContext.ask``: scripted answers, and a note of how it was asked."""

    def __init__(self, **by_key: object) -> None:
        self.by_key = by_key
        self.calls: list[tuple[str | None, dict[str, object]]] = []

    async def __call__(self, question: str, *, key: str | None = None, **overrides: object):
        self.calls.append((key, overrides))
        return self.by_key[str(key)]


@pytest.mark.parametrize(
    ("scenario_id", "key", "answer"),
    [
        ("S31", WEATHER_KEY, SimpleNamespace(in_scope=False, domains=[], citations=[], answer="x")),
        ("S38", "scope-logs", SimpleNamespace(conflicts=[], answer="An answer.")),
    ],
)
async def test_the_scenarios_the_cheapest_model_fails_in_some_runs_use_the_default_effort(
    scenario_id, key, answer
):
    ctx = context()
    ask = AskRecorder(**{key: answer})
    ctx.ask = ask  # type: ignore[method-assign]
    outcome = await CHECKS[scenario_id](ctx)
    assert outcome.passed, outcome.actual
    assert ask.calls == [(key, CAREFUL)]


@pytest.mark.parametrize(
    ("sub_question", "in_english"), [("How to roll back?", "yes"), ("Как?", "no")]
)
async def test_s33_passes_on_the_answer_and_only_reports_the_language_of_the_sub_question(
    sub_question, in_english
):
    answered = SimpleNamespace(
        in_scope=True,
        domains=[SimpleNamespace(domain="technical", status="answered", sub_query=sub_question)],
        citations=[object()],
    )
    ctx = context()
    ctx.ask = AskRecorder(bulgarian=answered)  # type: ignore[method-assign]
    outcome = await CHECKS["S33"](ctx)
    assert outcome.passed, outcome.actual
    assert f"the sub-question is in English: {in_english}" in outcome.actual
    assert "the result does not depend on it" in outcome.actual


async def test_s33_fails_when_nothing_answered():
    unanswered = SimpleNamespace(
        in_scope=True,
        domains=[SimpleNamespace(domain="technical", status="no_evidence", sub_query="q")],
        citations=[],
    )
    ctx = context()
    ctx.ask = AskRecorder(bulgarian=unanswered)  # type: ignore[method-assign]
    assert not (await CHECKS["S33"](ctx)).passed


def test_the_careful_weather_answer_has_its_own_cache_key():
    assert WEATHER_KEY != "weather"


class FakeFeedbackApi:
    """Answers /feedback like the API: 422 with the problems when the flags do not fit."""

    def __init__(self, in_scope_ids: set[str], markers: set[int]) -> None:
        self.in_scope_ids = in_scope_ids
        self.markers = markers
        self.posted: list[dict[str, Any]] = []

    async def post(self, url: str, *, json: dict[str, Any]) -> httpx.Response:
        self.posted.append(json)
        if json["query_id"] not in self.in_scope_ids:
            details = [{"field": "query_id", "message": "no agent answered"}]
        else:
            details = [
                {"field": f"flags.{i}.marker", "message": "no such source"}
                for i, f in enumerate(json["flags"])
                if f.get("marker") is not None and f["marker"] not in self.markers
            ]
        if not details:
            return httpx.Response(202, json={"status": "recorded", "weights": {}})
        return httpx.Response(422, json={"error": {"code": "invalid_feedback", "details": details}})


def feedback_check_setup(monkeypatch, citations, *, weather_in_scope=False):
    ctx = context()
    answered = SimpleNamespace(
        query_id="q-business", citations=[SimpleNamespace(marker=m) for m in citations]
    )
    weather = SimpleNamespace(query_id="q-weather")
    ask = AskRecorder(business=answered, **{WEATHER_KEY: weather})
    ctx.ask = ask  # type: ignore[method-assign]
    api = FakeFeedbackApi(
        {"q-business"} | ({"q-weather"} if weather_in_scope else set()), set(citations)
    )

    @asynccontextmanager
    async def fake_client():
        yield api

    monkeypatch.setattr(input_checks, "api_client", fake_client)
    return ctx, ask, api


async def test_s10_flags_a_source_the_answer_lacks_and_feedback_on_an_unanswered_query(
    monkeypatch,
):
    ctx, ask, api = feedback_check_setup(monkeypatch, [1, 2, 3])
    outcome = await CHECKS["S10"](ctx)
    assert outcome.passed, outcome.actual
    assert (WEATHER_KEY, CAREFUL) in ask.calls  # the out-of-scope query must really be one
    assert [f["marker"] for f in api.posted[0]["flags"]] == [4, 4]  # after the last source
    assert api.posted[1] == {
        "query_id": "q-weather",
        "rating": "down",
        "flags": [{"flag": "did_not_answer"}],
    }


async def test_s10_works_when_the_answer_cites_nothing(monkeypatch):
    ctx, _, api = feedback_check_setup(monkeypatch, [])
    outcome = await CHECKS["S10"](ctx)
    assert outcome.passed, outcome.actual
    assert api.posted[0]["flags"][0]["marker"] == 1


async def test_s10_fails_when_feedback_on_an_out_of_scope_query_is_accepted(monkeypatch):
    ctx, _, _ = feedback_check_setup(monkeypatch, [1], weather_in_scope=True)
    outcome = await CHECKS["S10"](ctx)
    assert not outcome.passed
    assert "HTTP 202" in outcome.actual
