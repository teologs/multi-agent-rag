"""One contract for every ``EscalationRepository``: idempotent, id-returning writes."""

from collections.abc import AsyncIterator

import pytest
import pytest_asyncio

from rag_system.db import DbLimits, create_pool, init_schema
from rag_system.escalation_store import EscalationRepository, PgEscalationRepository
from rag_system.schemas import EscalationItem
from tests.conftest import TEST_DSN, isolated_schema
from tests.fakes import InMemoryEscalationRepository


def item(domain="business", reason="no_evidence") -> EscalationItem:
    return EscalationItem(
        domain=domain,
        reason=reason,
        sub_query="a question",
        confidence=0.0,
        suggested_contact="Business operations (#biz-ops)",
    )


@pytest_asyncio.fixture(params=["memory", pytest.param("pgvector", marks=pytest.mark.integration)])
async def repository(request: pytest.FixtureRequest) -> AsyncIterator[EscalationRepository]:
    if request.param == "memory":
        yield InMemoryEscalationRepository()
        return
    async with isolated_schema() as schema:
        pool = await create_pool(TEST_DSN, schema=schema, limits=DbLimits(pool_max_size=3))
        try:
            await init_schema(pool)
            yield PgEscalationRepository(pool)
        finally:
            await pool.close()


async def test_every_item_gets_a_ticket_id(repository):
    recorded = await repository.record("q1", [item(), item("compliance", "low_confidence")])
    assert all(r.ticket_id for r in recorded)
    assert len({r.ticket_id for r in recorded}) == 2
    assert [r.domain for r in recorded] == ["business", "compliance"]


async def test_the_same_query_twice_returns_the_same_tickets(repository):
    first = await repository.record("q1", [item()])
    second = await repository.record("q1", [item()])
    assert first[0].ticket_id == second[0].ticket_id


async def test_another_query_or_reason_opens_a_new_ticket(repository):
    base = (await repository.record("q1", [item()]))[0]
    other_query = (await repository.record("q2", [item()]))[0]
    other_reason = (await repository.record("q1", [item(reason="policy_conflict")]))[0]
    assert len({base.ticket_id, other_query.ticket_id, other_reason.ticket_id}) == 3


async def test_recording_nothing_is_fine(repository):
    assert await repository.record("q1", []) == []
