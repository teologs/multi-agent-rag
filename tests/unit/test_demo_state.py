"""The notebook session: the token allowance, the running total and the production guard."""

from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import pytest

from rag_system.config import Settings
from rag_system.demo_state import (
    QUERY_ID_PREFIX,
    DemoError,
    DemoSession,
    TokenBudgetExceeded,
    database_now,
    estimated_cost_usd,
    reset_demo_state,
    reset_learned_state,
)
from rag_system.schemas import QueryResponse
from rag_system.usage import UsageSummary


def response(tokens_in=100, tokens_out=400, total_ms=2000, models=None) -> QueryResponse:
    return QueryResponse(
        query_id="q",
        in_scope=True,
        answer="a",
        domains=[],
        citations=[],
        total_ms=total_ms,
        debug={
            "usage": {
                "models": models or {"gpt-5-nano-2025": 3},
                "input_tokens": tokens_in,
                "output_tokens": tokens_out,
                "reasoning_tokens": 300,
            }
        },
    )


class FakeRunner:
    def __init__(self, *responses: QueryResponse) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def run(self, query, *, debug=False, query_id=None):
        self.calls.append({"query": query, "debug": debug, "query_id": query_id})
        return self.responses.pop(0)


def session(runner, max_tokens=10_000) -> DemoSession:
    return DemoSession(runner, "gpt-5-nano", max_tokens)


async def test_every_run_gets_a_demo_query_id_and_is_asked_with_debug_for_the_usage():
    runner = FakeRunner(response(), response())
    demo = session(runner)
    await demo.run("one?")
    await demo.run("two?")
    assert all(c["query_id"].startswith(QUERY_ID_PREFIX) for c in runner.calls)
    assert runner.calls[0]["query_id"] != runner.calls[1]["query_id"]
    assert all(c["debug"] is True for c in runner.calls)


async def test_the_debug_block_is_dropped_unless_the_caller_asked_for_it():
    demo = session(FakeRunner(response(), response()))
    assert (await demo.run("q")).debug is None
    assert (await demo.run("q", debug=True)).debug is not None


async def test_tokens_time_and_models_add_up_across_runs():
    demo = session(FakeRunner(response(100, 400, 2000), response(50, 100, 1000)))
    await demo.run("a")
    await demo.run("b")
    assert (demo.runs, demo.input_tokens, demo.output_tokens) == (2, 150, 500)
    assert demo.tokens == 650
    assert demo.seconds == pytest.approx(3.0)
    assert demo.reasoning_tokens == 600
    assert demo.models == {"gpt-5-nano-2025": 6}


async def test_a_response_without_usage_counts_as_a_run_with_no_tokens():
    demo = session(
        FakeRunner(
            QueryResponse(
                query_id="q", in_scope=True, answer="a", domains=[], citations=[], total_ms=0
            )
        )
    )
    await demo.run("a")
    assert (demo.runs, demo.tokens) == (1, 0)


async def test_the_allowance_stops_the_next_run_not_the_one_that_crossed_it():
    runner = FakeRunner(response(600, 500), response())
    demo = session(runner, max_tokens=1000)
    await demo.run("crosses the line")
    with pytest.raises(TokenBudgetExceeded, match="1100 tokens used of the 1000 allowed"):
        await demo.run("one too many")
    assert len(runner.calls) == 1


async def test_another_runner_can_be_used_for_one_run():
    main, other = FakeRunner(response()), FakeRunner(response())
    await session(main).run("q", runner=other)
    assert (len(main.calls), len(other.calls)) == (0, 1)


async def test_the_budget_line_reports_the_totals_and_an_estimate():
    demo = session(FakeRunner(response(1_000_000, 1_000_000)), max_tokens=5_000_000)
    await demo.run("q")
    line = demo.budget_line()
    assert "1 runs" in line
    assert "about $0.450" in line  # 1M x $0.05 + 1M x $0.40
    assert "2000000/5000000 tokens" in line


def test_a_model_without_a_price_gets_no_estimate():
    usage = UsageSummary(input_tokens=10, output_tokens=10)
    assert estimated_cost_usd("some-new-model", usage) is None
    assert estimated_cost_usd("gpt-5-nano-2025-08-07", usage) is not None
    assert "no price on file" in DemoSession(FakeRunner(), "some-new-model", 10).budget_line()


async def test_the_reset_refuses_to_run_in_production_before_touching_anything():
    class Untouchable:
        def __getattr__(self, name):
            raise AssertionError(f"touched {name}")

    settings = Settings(_env_file=None, app_env="prod")
    with pytest.raises(DemoError, match="APP_ENV=prod"):
        await reset_demo_state(settings, Untouchable(), Untouchable())  # type: ignore[arg-type]


class RecordingConnections:
    """A connection source that records the statements run on it."""

    def __init__(self) -> None:
        self.statements: list[str] = []

    @asynccontextmanager
    async def connection(self):
        yield self

    async def execute(self, sql, params=None):
        self.statements.append(" ".join(sql.split()))


class Cache:
    invalidated = 0

    def invalidate(self) -> None:
        self.invalidated += 1


async def test_resetting_the_learned_state_clears_what_was_learned_and_said_and_the_cache():
    connections, weights = RecordingConnections(), Cache()
    await reset_learned_state(connections, weights=weights)  # type: ignore[arg-type]
    assert connections.statements == [
        "UPDATE agent_weights SET weight = 1.0, n_updates = 0",
        "DELETE FROM document_weights",
        "DELETE FROM weight_changes",
        "DELETE FROM feedback",
    ]
    assert weights.invalidated == 1
    await reset_learned_state(connections)  # the caches are optional


async def test_the_start_of_a_notebook_run_is_read_from_the_database_clock():
    moment = datetime(2026, 12, 10, 14, 0, tzinfo=UTC)

    class Cursor:
        async def fetchone(self):
            return {"now": moment}

    class Conn:
        async def execute(self, sql, params=None):
            assert sql.strip().upper().startswith("SELECT NOW()")
            return Cursor()

    class Connections:
        @asynccontextmanager
        async def connection(self):
            yield Conn()

    assert await database_now(Connections()) == moment
