"""The scenario runner: every catalogue row has a check, and the offline checks pass."""

from datetime import date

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
from rag_system.scenario_checks import CHECKS, Outcome, ScenarioContext
from rag_system.scenario_checks.base import check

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

    def add(scenario_id: str, fn) -> None:
        check(scenario_id)(fn)
        added.append(scenario_id)

    yield add
    for scenario_id in added:
        del CHECKS[scenario_id]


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


# Checks that run the production code with scripted models or plain functions: no network.
OFFLINE = [
    "S13", "S19", "S20", "S21", "S22", "S23", "S24", "S27", "S30", "S34", "S35", "S37", "S40",
    "S41", "S53", "S54", "S56", "S58",
]  # fmt: skip


@pytest.mark.parametrize("scenario_id", OFFLINE)
async def test_the_offline_checks_pass(scenario_id):
    outcome = await CHECKS[scenario_id](context())
    assert outcome.passed, outcome.actual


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
