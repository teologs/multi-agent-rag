"""Records the strategy demo: the demo questions under several presets, and a stability check.

Every run goes through the stateless orchestrator (no query log, no tickets, neutral weights), so
nothing is written to the database. Runs are bounded by a semaphore and each finished cell is
handed to a callback at once, so an interrupted recording keeps what it has. Before any model is
called the plan is costed with the evaluation's price table and arithmetic; a plan over
``COST_LIMIT_USD`` needs an explicit yes.

Two uses: ``record_matrix`` (every question under every preset, for the notebook) and
``stability`` (one preset, a few questions, several times each, to see which question shows
parallel agents, a conflict and citations every time, for a video).
"""

import asyncio
import json
import logging
import math
import time
import uuid
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import openai
from pydantic import BaseModel, Field

from rag_system.config import Settings
from rag_system.errors import ConfigurationError
from rag_system.evaluation.costs import (
    Estimate,
    PriceTable,
    cost_usd,
    estimate_run,
    load_prices,
    settings_models,
)
from rag_system.evaluation.dataset import dump_json, write_text_atomic
from rag_system.evaluation.freeze import code_version
from rag_system.evaluation.manifest import describe_models, settings_that_matter
from rag_system.evaluation.results import RunRecord, is_broken, record_from_response
from rag_system.evaluation.runner import MAX_BROKEN_SHARE, MIN_RUNS_BEFORE_ABORT
from rag_system.pipeline import DEFAULT_PRESET, PRESETS, check_preset, describe
from rag_system.query_classifier import SharedRouting
from rag_system.schemas import ClassificationResult, QueryResponse
from rag_system.strategy_record import (
    DEFAULT_PRESETS,
    RECORD_FILE,
    ROUTING_FILE,
    VIDEO_FILE,
    Cell,
    DemoQuestion,
    RecordMeta,
    StrategyRecord,
    build_cell,
    error_cell,
    load_questions,
    load_record,
    merge_cells,
    routing_file_for,
)

logger = logging.getLogger(__name__)

COST_LIMIT_USD = 1.0
QUICK_PRESETS = ("naive_2step", "graded", "full")
VIDEO_QUESTIONS = ("conflict", "multi-domain", "vague")
# What a run of a preset costs next to the graded pipeline: an estimate to decide whether to
# ask, not a measurement. The two-step presets skip the grader; rerank reads three times the
# chunks; rewrite and HyDE add a call.
PRESET_COST_WEIGHT = {
    "naive_2step": 0.6,
    "hybrid_2step": 0.6,
    "graded": 1.0,
    "merged": 0.8,
    "merged_simple": 0.9,
    "rewrite": 1.1,
    "hyde": 1.2,
    "rerank": 1.4,
    "full": 1.5,
    "retry_rewrite": 1.1,  # the retry's extra call only happens when nothing was relevant
    "retry_hyde": 1.2,
}
OUT_OF_SCOPE_WEIGHT = 0.1  # the classifier answers alone: no agent, no synthesis
MIN_PARALLEL = 2  # agents asked in one run for it to show the fan-out


class PresetResponder(Protocol):
    """What the recorder calls: the orchestrator, or a fake in tests."""

    async def run(
        self,
        query: str,
        *,
        debug: bool = False,
        query_id: str | None = None,
        preset: str | None = None,
    ) -> QueryResponse:
        """Answer one question under a preset."""
        ...


@dataclass(frozen=True)
class Job:
    """One run to make: a question under a preset (``repeat`` numbers the repeats)."""

    question: DemoQuestion
    preset: str
    repeat: int = 0

    @property
    def label(self) -> str:
        """``preset/question``, for messages."""
        return f"{self.preset}/{self.question.id}" + (f"#{self.repeat + 1}" if self.repeat else "")


def select_questions(
    questions: Sequence[DemoQuestion], ids: Sequence[str] | None
) -> list[DemoQuestion]:
    """The questions with these ids (all when ``ids`` is None), in the order of the file."""
    if ids is None:
        return list(questions)
    known = {q.id for q in questions}
    unknown = [i for i in ids if i not in known]
    if unknown:
        raise ConfigurationError(
            f"unknown question {', '.join(unknown)}; valid questions: {', '.join(sorted(known))}"
        )
    return [q for q in questions if q.id in set(ids)]


def select_presets(names: Sequence[str] | None) -> list[str]:
    """The presets to run (the default ten when ``names`` is None); unknown names are refused."""
    chosen = list(dict.fromkeys(names)) if names else list(DEFAULT_PRESETS)
    for name in chosen:
        try:
            check_preset(name)
        except ValueError as exc:
            raise ConfigurationError(str(exc)) from exc
    return chosen


def plan_jobs(
    questions: Sequence[DemoQuestion], presets: Sequence[str], *, repeat: int = 1
) -> list[Job]:
    """Every question under every preset, ``repeat`` times, grouped by question."""
    return [Job(q, p, r) for q in questions for p in presets for r in range(repeat)]


def estimate_jobs(jobs: Sequence[Job], settings: Settings, prices: PriceTable) -> Estimate:
    """An upper bound for the plan: the evaluation's per-question estimate, weighted per preset.

    Each run counts as the evaluation's question estimate times its preset's weight (a question
    that will be refused counts a tenth), priced at the most expensive model of the settings.
    """
    weight = sum(
        PRESET_COST_WEIGHT.get(j.preset, 1.0)
        * (OUT_OF_SCOPE_WEIGHT if j.question.expected_behaviour == "out_of_scope" else 1.0)
        for j in jobs
    )
    return estimate_run(
        settings_models(settings),
        settings.llm_primary_model,
        questions=math.ceil(weight),
        judged=0,
        prices=prices,
    )


def check_budget(estimate: Estimate, *, yes: bool, limit_usd: float = COST_LIMIT_USD) -> None:
    """Stop (``ConfigurationError``) when the estimate is over the limit and nobody said yes."""
    if estimate.usd > limit_usd and not yes:
        raise ConfigurationError(
            f"the estimate (${estimate.usd:.2f}) is over ${limit_usd:.2f}; "
            "run a smaller plan (--questions, --presets) or pass --yes"
        )


def describe_plan(jobs: Sequence[Job], estimate: Estimate) -> str:
    """The plan and its estimate in a few lines, for the console."""
    questions = list(dict.fromkeys(j.question.id for j in jobs))
    presets = list(dict.fromkeys(j.preset for j in jobs))
    return (
        f"{len(jobs)} runs: {len(questions)} questions ({', '.join(questions)}) "
        f"x {len(presets)} presets ({', '.join(presets)})\n"
        f"estimate: {estimate.describe()} (an upper bound)"
    )


def now_iso() -> str:
    """The current UTC time to the second."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def load_routing(path: Path = ROUTING_FILE) -> dict[str, ClassificationResult]:
    """The routing of an earlier controlled recording, by question; empty when there is none."""
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return {q: ClassificationResult.model_validate(r) for q, r in raw.items()}
    except (OSError, ValueError) as exc:
        raise ConfigurationError(f"{path.name} is not a valid routing file: {exc}") from exc


def save_routing(path: Path, routing: dict[str, ClassificationResult]) -> None:
    """Write the routing by question, sorted, so the file diffs cleanly."""
    data = {q: routing[q].model_dump(mode="json") for q in sorted(routing)}
    write_text_atomic(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def make_meta(
    settings: Settings,
    prices: PriceTable,
    presets: Sequence[str],
    recorded_at: str,
    *,
    shared_routing: bool = False,
) -> RecordMeta:
    """What a recording was made with: models, the settings that matter, flags, no secrets."""
    return RecordMeta(
        shared_routing=shared_routing,
        recorded_at=recorded_at,
        code_version=code_version(),
        models=describe_models(settings),
        settings=settings_that_matter(settings),
        prices_as_of=prices.as_of,
        presets={name: describe(PRESETS[name]) for name in presets},
    )


@dataclass(frozen=True)
class RecorderConfig:
    """How the runs are executed."""

    concurrency: int = 4
    timeout_s: float = 60.0  # one run
    rate_limit_wait_s: float = 10.0


def never_reached_a_model(record: RunRecord) -> bool:
    """``is_broken``, except for a run that asked no domain: with shared routing it needs no call.

    An out-of-scope question whose routing was already known gets the fixed reply without any
    model call; that is the system working, not a provider failure.
    """
    asked_nothing = not record.routed and not record.classification_fallback
    return is_broken(record) and not asked_nothing


class StrategyRecorder:
    """Runs jobs with bounded concurrency and turns each response into a cell."""

    def __init__(
        self,
        responder: PresetResponder,
        prices: PriceTable,
        config: RecorderConfig = RecorderConfig(),
        *,
        clock: Callable[[], str] = now_iso,
        say: Callable[[str], None] = print,
    ) -> None:
        self._responder = responder
        self._prices = prices
        self._config = config
        self._clock = clock
        self._say = say
        self._gate = asyncio.Semaphore(config.concurrency)

    async def run(
        self, jobs: Sequence[Job], on_cell: Callable[[Cell], None] | None = None
    ) -> list[Cell]:
        """Run every job; ``on_cell`` gets each cell the moment it exists.

        A run that raises or times out becomes an error cell and the recording goes on. When
        most of the first runs never reached a model (no credit, an outage) the recording stops
        with ``ConfigurationError``; the cells so far were already handed to ``on_cell``.
        """
        cells: list[Cell] = []
        started = time.monotonic()
        bad = 0

        async def one(job: Job) -> None:
            nonlocal bad
            cell = await self._cell(job)
            cells.append(cell)
            bad += cell.status != "ok"
            if on_cell is not None:
                on_cell(cell)
            self._say(
                f"{len(cells)}/{len(jobs)} {job.label}: {cell.status}"
                + (f" ({cell.error})" if cell.error else f", {cell.behaviour}")
                + f", {time.monotonic() - started:.0f} s"
            )
            if len(cells) >= MIN_RUNS_BEFORE_ABORT and bad > len(cells) * MAX_BROKEN_SHARE:
                raise ConfigurationError(
                    f"{bad} of {len(cells)} runs failed or never reached a model: the provider "
                    "is failing (no credit? an outage?); stopped. The cells so far are kept"
                )

        try:
            async with asyncio.TaskGroup() as group:
                for job in jobs:
                    group.create_task(one(job))
        except* ConfigurationError as failure:
            raise failure.exceptions[0] from None
        return cells

    async def _cell(self, job: Job) -> Cell:
        async with self._gate:
            began = time.perf_counter()
            for attempt in (1, 2):
                try:
                    async with asyncio.timeout(self._config.timeout_s):
                        response = await self._responder.run(
                            job.question.question,
                            debug=True,
                            query_id=f"strategy-{uuid.uuid4().hex[:12]}",
                            preset=job.preset,
                        )
                except openai.RateLimitError as exc:
                    if attempt == 1:  # the client already retried; wait once and try again
                        await asyncio.sleep(self._config.rate_limit_wait_s)
                        continue
                    return self._error(job, f"RateLimitError: {exc}", began)
                except TimeoutError:
                    return self._error(job, f"timeout after {self._config.timeout_s:g} s", began)
                except (
                    Exception
                ) as exc:  # containment boundary: one failed run must not stop the rest
                    logger.warning("%s failed: %s", job.label, exc)
                    return self._error(job, f"{type(exc).__name__}: {exc}", began)
                return self._built(job, response)
        raise AssertionError("unreachable")  # pragma: no cover

    def _error(self, job: Job, message: str, began: float) -> Cell:
        return error_cell(
            job.question,
            job.preset,
            message,
            recorded_at=self._clock(),
            latency_ms=int((time.perf_counter() - began) * 1000),
            repeat=job.repeat,
        )

    def _built(self, job: Job, response: QueryResponse) -> Cell:
        record = record_from_response(job.question.id, job.repeat, response)
        cost, unpriced = cost_usd(record.usage.by_model, self._prices)
        return build_cell(
            job.question,
            job.preset,
            response,
            recorded_at=self._clock(),
            broken=never_reached_a_model(record),
            cost_usd=cost,
            unpriced_models=unpriced,
            repeat=job.repeat,
        )


# ---------------------------------------------------------------------------------------------
# The strategies recording
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MatrixRequest:
    """What to record: which questions under which presets, and how."""

    questions: list[DemoQuestion]
    presets: list[str]
    config: RecorderConfig = RecorderConfig()
    yes: bool = False
    # every question of the set: the record keeps one cell per question, so a run of a few of
    # them is merged into the whole (the requested ones when it is None)
    all_questions: list[DemoQuestion] | None = None


async def record_strategies(  # noqa: PLR0913 - the pieces that touch the outside world
    responder: PresetResponder,
    settings: Settings,
    request: MatrixRequest,
    *,
    path: Path | None = RECORD_FILE,
    prices: PriceTable | None = None,
    clock: Callable[[], str] = now_iso,
    say: Callable[[str], None] = print,
    routing: SharedRouting | None = None,
) -> StrategyRecord:
    """Run the request and return the record: merged into the stored one at ``path``, if any.

    With a ``path`` the stored record is read first, every finished cell is merged and written
    at once (a crash or Ctrl+C keeps them), and only the requested cells change. Without one
    (the notebook's live mode) the record is built from these cells alone and nothing is written.

    ``routing`` is the shared classifier the responder uses, if any: the record then says the
    comparison held the routing fixed, and with a ``path`` the routing is saved next to the
    record (``routing.json``), so a later partial re-run reuses it.
    """
    prices = prices or load_prices()
    jobs = plan_jobs(request.questions, request.presets)
    estimate = estimate_jobs(jobs, settings, prices)
    say(describe_plan(jobs, estimate))
    check_budget(estimate, yes=request.yes)
    stored = load_record(path) if path is not None else None
    meta = make_meta(settings, prices, request.presets, clock(), shared_routing=routing is not None)
    if stored is not None and (differences := stored.meta.differences(meta)):
        say("note: the other cells were recorded with other settings: " + "; ".join(differences))
    questions = request.all_questions or request.questions
    current = stored

    def keep(cell: Cell) -> None:
        nonlocal current
        current = merge_cells(current, [cell], meta=meta, questions=questions)
        if path is not None:
            write_text_atomic(path, dump_json(current))

    recorder = StrategyRecorder(responder, prices, request.config, clock=clock, say=say)
    try:
        cells = await recorder.run(jobs, keep)
    finally:
        if routing is not None and path is not None:
            save_routing(routing_file_for(path), routing.known())
    failed = sum(c.status != "ok" for c in cells)
    if failed:
        say(f"{failed} cells did not finish; a good earlier recording of the same cell was kept")
    return merge_cells(stored, cells, meta=meta, questions=questions)


# ---------------------------------------------------------------------------------------------
# The stability check
# ---------------------------------------------------------------------------------------------


class Stability(BaseModel):
    """How steadily one question behaved over its repeats (one preset)."""

    question_id: str
    runs: int
    failed: int  # error and broken runs
    routing_exact: int
    parallel: int  # runs that asked two or more agents
    cited: int  # runs whose answer cites at least one document
    conflict_reported: int
    winner_ok: int | None  # conflict questions: runs where the expected winner won
    docs_ok: int | None
    confidence: dict[str, int] = Field(default_factory=dict)
    median_latency_ms: float | None = None

    def steady(self, expect_conflict: bool) -> bool:
        """True when every run worked, routed exactly, asked agents in parallel and cited.

        For a conflict question every run must also report the conflict with the right winner.
        """
        ok = self.failed == 0 and self.parallel == self.runs and self.cited == self.runs
        if expect_conflict:
            ok = ok and self.conflict_reported == self.runs and self.winner_ok == self.runs
        return ok and self.routing_exact == self.runs


class VideoCheck(BaseModel):
    """The stability check as written to ``video_candidates.json``."""

    meta: RecordMeta
    preset: str
    repeat: int
    summary: list[Stability]
    runs: list[Cell]


def stability(questions: Sequence[DemoQuestion], cells: Sequence[Cell]) -> list[Stability]:
    """One ``Stability`` per question that has runs."""
    out = []
    for q in questions:
        runs = [c for c in cells if c.question_id == q.id]
        if not runs:
            continue
        good = [c for c in runs if c.status == "ok"]
        checks = [c.checks for c in good if c.checks is not None]
        latencies = sorted(c.latency_ms for c in good)
        out.append(
            Stability(
                question_id=q.id,
                runs=len(runs),
                failed=len(runs) - len(good),
                routing_exact=sum(ch.routing_ok for ch in checks),
                parallel=sum(len(c.routed) >= MIN_PARALLEL for c in good),
                cited=sum(bool(c.cited_doc_ids) for c in good),
                conflict_reported=sum(bool(c.conflicts) for c in good),
                winner_ok=sum(ch.winner_ok is True for ch in checks)
                if q.expected_winner_doc_id
                else None,
                docs_ok=sum(ch.docs_ok is True for ch in checks) if q.expected_doc_ids else None,
                confidence=dict(Counter(c.confidence_level or "none" for c in good)),
                median_latency_ms=latencies[len(latencies) // 2] if latencies else None,
            )
        )
    return out


def describe_stability(questions: Sequence[DemoQuestion], summary: Sequence[Stability]) -> str:
    """The stability check as a table for the console, one question per line."""
    by_id = {q.id: q for q in questions}
    rows = [
        [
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
    ]
    for s in summary:
        steady = s.steady(by_id[s.question_id].expected_behaviour == "conflict")
        rows.append(
            [
                s.question_id,
                str(s.runs),
                f"{s.routing_exact}/{s.runs}",
                f"{s.parallel}/{s.runs}",
                f"{s.cited}/{s.runs}",
                f"{s.conflict_reported}/{s.runs}",
                "-" if s.winner_ok is None else f"{s.winner_ok}/{s.runs}",
                ", ".join(f"{n} {level}" for level, n in sorted(s.confidence.items())) or "-",
                "yes" if steady else "no",
            ]
        )
    widths = [max(len(row[col]) for row in rows) for col in range(len(rows[0]))]
    return "\n".join(
        "  ".join(cell.ljust(w) for cell, w in zip(row, widths, strict=True)).rstrip()
        for row in rows
    )


async def record_video_check(  # noqa: PLR0913 - the pieces that touch the outside world
    responder: PresetResponder,
    settings: Settings,
    questions: Sequence[DemoQuestion],
    *,
    repeat: int = 3,
    preset: str = DEFAULT_PRESET,
    config: RecorderConfig = RecorderConfig(),
    yes: bool = False,
    path: Path | None = VIDEO_FILE,
    prices: PriceTable | None = None,
    clock: Callable[[], str] = now_iso,
    say: Callable[[str], None] = print,
) -> VideoCheck:
    """Run each candidate ``repeat`` times under ``preset`` and write the stability check."""
    if repeat < 1:
        raise ConfigurationError("--repeat must be at least 1")
    prices = prices or load_prices()
    jobs = plan_jobs(questions, [preset], repeat=repeat)
    estimate = estimate_jobs(jobs, settings, prices)
    say(describe_plan(jobs, estimate))
    check_budget(estimate, yes=yes)
    recorder = StrategyRecorder(responder, prices, config, clock=clock, say=say)
    cells = await recorder.run(jobs)
    cells.sort(key=lambda c: ([q.id for q in questions].index(c.question_id), c.repeat))
    check = VideoCheck(
        meta=make_meta(settings, prices, [preset], clock()),
        preset=preset,
        repeat=repeat,
        summary=stability(questions, cells),
        runs=cells,
    )
    if path is not None:
        write_text_atomic(path, dump_json(check))
    say(describe_stability(questions, check.summary))
    return check


# ---------------------------------------------------------------------------------------------
# The notebook's entry point
# ---------------------------------------------------------------------------------------------

NOTEBOOK_MODES = ("recorded", "live", "quick")


async def notebook_record(  # noqa: PLR0913 - the mode, the outside world and the routing
    mode: str,
    settings: Settings,
    make_responder: Callable[[], PresetResponder],
    *,
    path: Path = RECORD_FILE,
    say: Callable[[str], None] = print,
    routing: SharedRouting | None = None,
) -> StrategyRecord | None:
    """The record the notebook shows.

    ``recorded`` (the default) reads the committed file at no cost and returns None when there
    is none. ``live`` runs every question under the default presets and ``quick`` under three,
    through the responder ``make_responder`` builds (only then). The result is shown but not
    written, so the committed recording is never replaced by a reader's run. A live plan over
    the cost limit stops with an error.
    """
    if mode not in NOTEBOOK_MODES:
        raise ConfigurationError(
            f"DEMO_STRATEGIES must be one of {', '.join(NOTEBOOK_MODES)}, not {mode!r}"
        )
    if mode == "recorded":
        return load_record(path)
    presets = list(QUICK_PRESETS if mode == "quick" else DEFAULT_PRESETS)
    request = MatrixRequest(load_questions(), presets)
    return await record_strategies(
        make_responder(), settings, request, path=None, say=say, routing=routing
    )
