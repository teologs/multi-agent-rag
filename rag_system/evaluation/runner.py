"""Runs questions through the system, one record per run, written as each one finishes.

Records are appended to ``records.jsonl`` the moment they exist, so an interrupted run (Ctrl+C,
a crash) keeps everything done so far and ``resume`` continues from there. A run that raises or
times out becomes an error record: it counts as a failed item in the behaviour metrics and in
the error rate, and the run goes on. The judge runs inside the same task, so progress counts
fully graded items.
"""

import asyncio
import logging
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import openai

from rag_system.errors import ConfigurationError
from rag_system.evaluation.golden import GoldenItem
from rag_system.evaluation.judge import AnswerJudge, needs_judge
from rag_system.evaluation.results import RunRecord, error_record, is_broken, record_from_response
from rag_system.schemas import QueryResponse

logger = logging.getLogger(__name__)

RATE_LIMIT_WAIT_S = 10.0
PROGRESS_EVERY = 10
MIN_RUNS_BEFORE_ABORT = 10  # judge the provider only after this many runs
MAX_BROKEN_SHARE = 0.5


class Responder(Protocol):
    """What the runner calls: the orchestrator, or a fake in tests."""

    async def run(
        self, query: str, *, debug: bool = False, query_id: str | None = None
    ) -> QueryResponse:
        """Answer one question."""
        ...


@dataclass(frozen=True)
class RunnerConfig:
    """How a run is executed."""

    concurrency: int = 4
    timeout_s: float = 60.0  # one question, the judge excluded
    rate_limit_wait_s: float = RATE_LIMIT_WAIT_S
    progress_every: int = PROGRESS_EVERY


@dataclass
class Progress:
    """The counters behind the progress line."""

    total: int
    done: int = 0
    errors: int = 0
    tokens: int = 0
    broken: int = 0
    started: float = 0.0

    def line(self) -> str:
        """``done/total, errors, elapsed, tokens``."""
        elapsed = time.monotonic() - self.started
        return (
            f"{self.done}/{self.total} done, {self.errors} errors, {self.broken} broken, "
            f"{elapsed:.0f} s, {self.tokens:,} tokens so far"
        )


def read_records(path: Path) -> list[RunRecord]:
    """The records a run has written so far (none when the file does not exist)."""
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [RunRecord.model_validate_json(line) for line in lines if line.strip()]


class Runner:
    """Runs items (optionally several times each) and keeps a judge's verdict with each record."""

    def __init__(
        self,
        responder: Responder,
        judge: AnswerJudge | None,
        config: RunnerConfig = RunnerConfig(),
        *,
        say: Callable[[str], None] = print,
    ) -> None:
        self._responder = responder
        self._judge = judge
        self._config = config
        self._say = say
        self._gate = asyncio.Semaphore(config.concurrency)

    async def run(
        self, items: Sequence[GoldenItem], records_path: Path, *, repeat: int = 1
    ) -> list[RunRecord]:
        """Run every ``(item, repeat)`` not yet in ``records_path``; return all records.

        Cancellation (Ctrl+C) leaves the file valid: each line is a whole record.
        """
        records_path.parent.mkdir(parents=True, exist_ok=True)
        done = read_records(records_path)
        finished = {(r.item_id, r.rep) for r in done}
        todo = [(i, rep) for rep in range(repeat) for i in items if (i.id, rep) not in finished]
        progress = Progress(total=len(todo), started=time.monotonic())
        new: list[RunRecord] = []
        with records_path.open("a", encoding="utf-8") as out:

            async def one(item: GoldenItem, rep: int) -> None:
                record = await self._record(item, rep)
                out.write(record.model_dump_json() + "\n")
                out.flush()
                new.append(record)
                progress.done += 1
                progress.errors += record.error is not None
                progress.broken += is_broken(record)
                if (
                    progress.done >= MIN_RUNS_BEFORE_ABORT
                    and progress.broken > progress.done * MAX_BROKEN_SHARE
                ):
                    raise ConfigurationError(
                        f"{progress.broken} of {progress.done} runs never reached a model: the "
                        "provider is failing (no credit? an outage?); stopped. The records so "
                        "far are kept; --resume continues"
                    )
                progress.tokens += record.usage.input_tokens + record.usage.output_tokens
                if (
                    progress.done % self._config.progress_every == 0
                    or progress.done == progress.total
                ):
                    self._say(progress.line())

            try:
                async with asyncio.TaskGroup() as group:
                    for item, rep in todo:
                        group.create_task(one(item, rep))
            except* ConfigurationError as failure:
                raise failure.exceptions[0] from None
        return [*done, *new]

    async def _record(self, item: GoldenItem, rep: int) -> RunRecord:
        async with self._gate:
            record = await self._respond(item, rep)
            if self._judge is not None and needs_judge(item, record):
                try:
                    record.judge = await self._judge.score(item, record)
                except Exception as exc:  # containment boundary: a failed grade is not a failed run
                    logger.warning("The judge failed on %s: %s", item.id, exc)
                    record.judge_error = f"{type(exc).__name__}: {exc}"[:300]
            return record

    async def _respond(self, item: GoldenItem, rep: int) -> RunRecord:
        started = time.perf_counter()
        for attempt in (1, 2):
            try:
                async with asyncio.timeout(self._config.timeout_s):
                    response = await self._responder.run(
                        item.question, debug=True, query_id=f"eval-{uuid.uuid4().hex[:12]}"
                    )
            except openai.RateLimitError as exc:
                if attempt == 1:  # the client already retried; wait once and try again
                    await asyncio.sleep(self._config.rate_limit_wait_s)
                    continue
                return error_record(item.id, rep, f"RateLimitError: {exc}", _ms(started))
            except TimeoutError:
                return error_record(
                    item.id, rep, f"timeout after {self._config.timeout_s:g} s", _ms(started)
                )
            except (
                Exception
            ) as exc:  # containment boundary: one failed question must not stop a run
                logger.warning("%s failed: %s", item.id, exc)
                return error_record(item.id, rep, f"{type(exc).__name__}: {exc}", _ms(started))
            return record_from_response(item.id, rep, response)
        raise AssertionError("unreachable")  # pragma: no cover


def _ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)
