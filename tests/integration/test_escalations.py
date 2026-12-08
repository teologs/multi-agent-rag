"""Escalation tickets in a real Postgres: one row per query, domain and reason."""

import asyncio

import psycopg
import pytest

from rag_system.db import LazyPool, create_pool, init_schema
from rag_system.errors import KnowledgeBaseUnavailable
from rag_system.escalation_store import PgEscalationRepository
from rag_system.schemas import EscalationItem
from tests.conftest import TEST_DSN, isolated_schema

pytestmark = pytest.mark.integration


def item(reason="no_evidence") -> EscalationItem:
    return EscalationItem(
        domain="business", reason=reason, sub_query="q", confidence=0.0, suggested_contact="c"
    )


async def test_the_same_query_twice_leaves_one_row_and_one_ticket():
    async with isolated_schema() as schema:
        pool = await create_pool(TEST_DSN, schema=schema)
        try:
            await init_schema(pool)
            repository = PgEscalationRepository(pool)
            first, second = await asyncio.gather(
                repository.record("q1", [item()]), repository.record("q1", [item()])
            )
            assert first[0].ticket_id == second[0].ticket_id
            async with pool.connection() as conn:
                cur = await conn.execute("SELECT count(*) AS n, min(status) AS s FROM escalations")
                row = await cur.fetchone()
            assert (row["n"], row["s"]) == (1, "open")
        finally:
            await pool.close()


async def test_an_unknown_reason_is_rejected_by_the_database():
    async with isolated_schema() as schema:
        pool = await create_pool(TEST_DSN, schema=schema)
        try:
            await init_schema(pool)
            bad = item().model_copy(update={"reason": "because"})
            with pytest.raises(psycopg.errors.CheckViolation):
                await PgEscalationRepository(pool).record("q1", [bad])
        finally:
            await pool.close()


async def test_a_closed_pool_is_reported_as_knowledge_base_unavailable():
    async with isolated_schema() as schema:
        pool = await create_pool(TEST_DSN, schema=schema)
        await init_schema(pool)
        await pool.close()
        with pytest.raises(KnowledgeBaseUnavailable):
            await PgEscalationRepository(pool).record("q1", [item()])


async def test_a_lazy_pool_opens_on_first_use_creates_the_schema_and_closes_twice():
    async with isolated_schema() as schema:
        pool = LazyPool(f"{TEST_DSN}?options=-csearch_path%3D{schema}")
        await pool.close()  # before any use: harmless
        async with pool.connection() as conn:
            cur = await conn.execute("SELECT count(*) AS n FROM escalations")
            assert (await cur.fetchone())["n"] == 0
        await pool.close()
        await pool.close()
