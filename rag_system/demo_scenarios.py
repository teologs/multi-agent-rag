"""Run the scenarios of ``docs/scenarios.md`` as self-checking notebook cells.

The catalogue says what each scenario is and what should happen; ``scenario_checks`` does it
against the real system and reports what it saw. This module joins the two: for every scenario
it prints the id, the expectation, what happened and ``PASS``, ``FAIL`` or ``KNOWN``, so the
committed notebook output is evidence and not a claim. A check that raises is a ``FAIL`` with the
exception named, never a hidden skip. ``KNOWN`` is a failed check of a scenario that declares a
known limitation of the default models: it shows the reason and is not counted as a failure.
"""

import logging
import re
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from IPython.display import HTML, Markdown, display

from rag_system.config import Settings
from rag_system.demo import html_table
from rag_system.demo_state import DemoSession
from rag_system.models import ModelRole
from rag_system.scenario_checks import CHECKS, KNOWN_LIMITATIONS, ScenarioContext
from rag_system.scenario_checks.base import ROOT

logger = logging.getLogger(__name__)

CATALOGUE = ROOT / "docs" / "scenarios.md"
RESULTS_KEY = "scenario-results"
_ROW = re.compile(r"^\| (S\d+) \| (.*) \|$")
_CELLS = 5  # scenario, expected, handled by, proved by, demo


@dataclass(frozen=True)
class ScenarioSpec:
    """One row of the catalogue."""

    id: str
    group: str
    scenario: str
    expected: str
    demo: str


@dataclass(frozen=True)
class ScenarioResult:
    """What running one scenario showed."""

    spec: ScenarioSpec
    passed: bool
    actual: str
    seconds: float
    known_limitation: str | None = None  # the reason, when the scenario declares one

    @property
    def verdict(self) -> str:
        """``PASS``, ``KNOWN`` (failed, but a declared limitation) or ``FAIL``."""
        if self.passed:
            return "PASS"
        return "KNOWN" if self.known_limitation else "FAIL"

    @property
    def shown(self) -> str:
        """What happened; a known limitation is followed by its reason."""
        if self.verdict == "KNOWN":
            return f"{self.actual} (known limitation: {self.known_limitation})"
        return self.actual


def load_catalogue(path: Path = CATALOGUE) -> list[ScenarioSpec]:
    """The scenarios of the catalogue, in order, each with its group heading."""
    specs: list[ScenarioSpec] = []
    group = ""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            group = line.removeprefix("## ").strip()
        match = _ROW.match(line)
        if match:
            cells = [c.strip() for c in match.group(2).split(" | ")]
            if len(cells) != _CELLS:
                raise ValueError(f"{match.group(1)}: expected {_CELLS} columns, got {len(cells)}")
            scenario, expected, _handled, _proved, demo = cells
            specs.append(ScenarioSpec(match.group(1), group, scenario, expected, demo))
    return specs


def groups(path: Path = CATALOGUE) -> list[str]:
    """The group names, in catalogue order."""
    return list(dict.fromkeys(spec.group for spec in load_catalogue(path)))


async def run_scenario(ctx: ScenarioContext, spec: ScenarioSpec) -> ScenarioResult:
    """Run one scenario's check; a missing check or an exception is a FAIL with the reason."""
    started = time.perf_counter()
    check = CHECKS.get(spec.id)
    known: str | None = None
    if check is None:
        passed, actual = False, "no check is registered for this scenario"
    else:
        try:
            outcome = await check(ctx)
            passed, actual = outcome.passed, outcome.actual
            known = KNOWN_LIMITATIONS.get(spec.id)  # only a failed outcome, never an exception
        except Exception as exc:  # a failing check is a result to show, not a crash
            logger.exception("Scenario %s raised", spec.id)
            passed, actual = False, f"raised {type(exc).__name__}: {exc}"
        finally:
            await ctx.cleanup()
    result = ScenarioResult(spec, passed, actual, time.perf_counter() - started, known)
    ctx.cache.setdefault(RESULTS_KEY, {})[spec.id] = result
    return result


def results_table(results: Sequence[ScenarioResult]) -> str:
    """HTML table: id, scenario, expected, what happened, mode, verdict (PASS, FAIL or KNOWN)."""
    return html_table(
        ["id", "scenario", "expected", "what happened", "mode", "result"],
        [
            (r.spec.id, r.spec.scenario, r.spec.expected, r.shown, r.spec.demo, r.verdict)
            for r in results
        ],
    )


async def run_scenarios(
    ctx: ScenarioContext, group: str | None = None, ids: Iterable[str] | None = None
) -> list[ScenarioResult]:
    """Run the scenarios of one group (or the given ids), display the table and return it."""
    wanted = set(ids) if ids is not None else None
    specs = [
        s
        for s in load_catalogue()
        if (group is None or s.group == group) and (wanted is None or s.id in wanted)
    ]
    if not specs:
        raise ValueError(f"no scenario matches group={group!r} ids={sorted(wanted or [])}")
    results = [await run_scenario(ctx, spec) for spec in specs]
    display(HTML(results_table(results)))
    return results


def summary_table(ctx: ScenarioContext) -> str:
    """HTML table of every catalogue scenario with its latest result (NOT RUN when absent)."""
    done: dict[str, ScenarioResult] = ctx.cache.get(RESULTS_KEY, {})
    rows = []
    for spec in load_catalogue():
        result = done.get(spec.id)
        rows.append(
            (spec.id, spec.group, spec.scenario, spec.demo, result.verdict if result else "NOT RUN")
        )
    return html_table(["id", "group", "scenario", "mode", "result"], rows)


def show_summary(ctx: ScenarioContext) -> None:
    """Display the summary table and one line with the totals."""
    done: dict[str, ScenarioResult] = ctx.cache.get(RESULTS_KEY, {})
    total = len(load_catalogue())
    passed = sum(1 for r in done.values() if r.verdict == "PASS")
    known = sum(1 for r in done.values() if r.verdict == "KNOWN")
    display(HTML(summary_table(ctx)))
    failed, not_run = len(done) - passed - known, total - len(done)
    known_text = f", {known} KNOWN (a declared limitation)" if known else ""
    display(
        Markdown(
            f"**{passed} of {total} scenarios PASS**{known_text}, {failed} FAIL, {not_run} not run."
        )
    )


def run_record(settings: Settings, session: DemoSession, today: date | None = None) -> str:
    """The closing record of a notebook run: when, which models and efforts, how long, how much."""
    efforts = ", ".join(
        f"{role.value}={settings.reasoning_effort_for(role) or 'default'}" for role in ModelRole
    )
    models = ", ".join(
        f"{role.value}={settings.primary_model_for(role)}"
        for role in (ModelRole.CLASSIFIER, ModelRole.GENERATOR, ModelRole.CONFLICT)
    )
    fallback_effort = settings.llm_fallback_reasoning_effort or "default"
    return (
        "**Run record**\n\n"
        f"- date: {(today or date.today()).isoformat()}\n"
        f"- models: {models}; fallback={settings.llm_fallback_model}\n"
        f"- reasoning effort: {efforts}; fallback={fallback_effort}\n"
        f"- total time: {session.elapsed_s:.0f} s\n"
        f"- tokens: {session.input_tokens} input + {session.output_tokens} output "
        f"({session.reasoning_tokens} reasoning); {session.budget_line()}"
    )


def show_run_record(settings: Settings, session: DemoSession) -> None:
    """Display the run record (the notebook check requires it in the last cell)."""
    display(Markdown(run_record(settings, session)))
