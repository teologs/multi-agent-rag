"""The runner: resume, error records, timeouts, judge failures and repeats."""

import asyncio

import httpx2
import openai
import pytest

from rag_system.errors import ConfigurationError
from rag_system.evaluation.cache import ResponseCache
from rag_system.evaluation.judge import AnswerJudge
from rag_system.evaluation.llm_calls import CachedLlm
from rag_system.evaluation.runner import Runner, RunnerConfig, read_records
from tests.eval_fakes import ScriptedBackend
from tests.eval_run_fakes import FakeResponder, make_item, make_response, verdict

ITEMS = [make_item(f"q{n}") for n in range(3)]
FAST = RunnerConfig(concurrency=2, timeout_s=1, rate_limit_wait_s=0, progress_every=2)


def judge(tmp_path, answer=None):
    backend = ScriptedBackend(answer or (lambda p: verdict(["present", "present"], [True])))
    return AnswerJudge(CachedLlm(backend, ResponseCache(tmp_path), model="j", effort=None))


def runner(tmp_path, responder, **kw):
    lines: list[str] = []
    return Runner(responder, judge(tmp_path), FAST, say=lines.append, **kw), lines


async def test_every_item_gets_a_record_with_a_verdict_and_progress_is_reported(tmp_path):
    run, lines = runner(tmp_path, FakeResponder())
    records = await run.run(ITEMS, tmp_path / "records.jsonl")
    assert sorted(r.item_id for r in records) == ["q0", "q1", "q2"]
    assert all(r.judge is not None and r.error is None for r in records)
    assert lines[-1].startswith("3/3 done, 0 errors")


async def test_resume_skips_what_is_done(tmp_path):
    path = tmp_path / "records.jsonl"
    first = FakeResponder()
    run, _ = runner(tmp_path, first)
    await run.run(ITEMS[:2], path)
    second = FakeResponder()
    run, _ = runner(tmp_path, second)
    records = await run.run(ITEMS, path)
    assert second.questions == [ITEMS[2].question]
    assert len(records) == 3
    assert len(read_records(path)) == 3


async def test_a_failing_question_becomes_an_error_record_and_the_run_goes_on(tmp_path):
    responder = FakeResponder(lambda q: RuntimeError("boom") if "q1" in q else make_response())
    run, lines = runner(tmp_path, responder)
    records = {r.item_id: r for r in await run.run(ITEMS, tmp_path / "r.jsonl")}
    assert records["q1"].error == "RuntimeError: boom"
    assert records["q0"].error is None
    assert "1 errors" in lines[-1]


async def test_a_question_over_the_time_limit_is_an_error_record(tmp_path):
    class Slow(FakeResponder):
        async def run(self, query, **kw):
            await asyncio.sleep(5)

    run = Runner(Slow(), None, RunnerConfig(concurrency=1, timeout_s=0.05), say=lambda _: None)
    [record] = await run.run(ITEMS[:1], tmp_path / "r.jsonl")
    assert record.error == "timeout after 0.05 s"


async def test_a_rate_limit_is_retried_once_then_recorded(tmp_path):
    error = openai.RateLimitError(
        "slow down",
        response=httpx2.Response(429, request=httpx2.Request("POST", "http://x")),
        body=None,
    )
    calls = []

    def answer(question):
        calls.append(question)
        return error if len(calls) == 1 else make_response()

    run, _ = runner(tmp_path, FakeResponder(answer))
    [first] = await run.run(ITEMS[:1], tmp_path / "a.jsonl")
    assert first.error is None
    assert len(calls) == 2
    run, _ = runner(tmp_path, FakeResponder(lambda q: error))
    [second] = await run.run(ITEMS[:1], tmp_path / "b.jsonl")
    assert (second.error or "").startswith("RateLimitError")


async def test_a_judge_failure_is_recorded_on_the_record_not_as_a_failed_run(tmp_path):
    bad = judge(tmp_path, lambda p: RuntimeError("judge down"))
    run = Runner(FakeResponder(), bad, FAST, say=lambda _: None)
    [record] = await run.run(ITEMS[:1], tmp_path / "r.jsonl")
    assert record.error is None
    assert record.judge is None
    assert (record.judge_error or "").startswith("RuntimeError")


async def test_repeats_run_each_item_each_time(tmp_path):
    responder = FakeResponder()
    run, _ = runner(tmp_path, responder)
    records = await run.run(ITEMS[:2], tmp_path / "r.jsonl", repeat=3)
    assert len(records) == 6
    assert sorted({r.rep for r in records}) == [0, 1, 2]
    assert len(responder.questions) == 6


async def test_the_system_is_asked_with_debug_on(tmp_path):
    run, _ = runner(tmp_path, FakeResponder())  # the fake asserts debug=True
    await run.run(ITEMS[:1], tmp_path / "r.jsonl")


@pytest.mark.parametrize("limit", [1, 2])
async def test_the_concurrency_limit_is_respected(tmp_path, limit):
    active = peak = 0

    class Counting(FakeResponder):
        async def run(self, query, **kw):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1
            return make_response()

    run = Runner(Counting(), None, RunnerConfig(concurrency=limit, timeout_s=1), say=lambda _: None)
    await run.run(ITEMS, tmp_path / f"r{limit}.jsonl")
    assert peak <= limit


async def test_a_run_stops_when_most_runs_never_reach_a_model(tmp_path):
    class Down(FakeResponder):
        async def run(self, query, **kw):
            await asyncio.sleep(0.01)  # so the stop reaches the tasks still waiting
            return await super().run(query, **kw)

    down = Down(lambda q: make_response().model_copy(update={"classification_fallback": True}))
    items = [make_item(f"q{n}") for n in range(30)]
    run = Runner(down, None, RunnerConfig(concurrency=1, timeout_s=1), say=lambda _: None)
    with pytest.raises(ConfigurationError, match="provider is failing"):
        await run.run(items, tmp_path / "r.jsonl")
    kept = read_records(tmp_path / "r.jsonl")
    assert 10 <= len(kept) < 30  # what was done is kept, so --resume can continue
