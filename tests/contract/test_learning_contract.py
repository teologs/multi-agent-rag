"""One contract for the query log, feedback and weight repositories."""

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import psycopg
import pytest
import pytest_asyncio

from rag_system.db import DbLimits, create_pool, init_schema
from rag_system.learning import LearningPolicy, ema_step
from rag_system.log_store import (
    FeedbackRepository,
    PgFeedbackRepository,
    PgQueryLogRepository,
    PgWeightRepository,
    QueryLogRepository,
    WeightRepository,
)
from rag_system.records import (
    CreditResult,
    CreditStep,
    DocumentKey,
    DomainLog,
    FeedbackRecord,
    LoggedCitation,
    QueryLogEntry,
    ResolvedFlag,
    WeightChange,
)
from rag_system.review_store import PgReviewRepository, ReviewRepository
from tests.conftest import TEST_DSN, isolated_schema
from tests.fakes import InMemoryLearning, InMemoryQueryLog, InMemoryReview


@dataclass
class Repositories:
    logs: QueryLogRepository
    feedback: FeedbackRepository
    weights: WeightRepository
    review: ReviewRepository
    pool: Any = None

    async def have_document(self, doc_id: str, version: int = 1) -> DocumentKey:
        """Make sure the document exists (a document weight belongs to a row of ``documents``)."""
        if self.pool is not None:
            async with self.pool.connection() as conn:
                await conn.execute(
                    "INSERT INTO documents (doc_id, version, domain, title) "
                    "VALUES (%s, %s, 'technical', 't') ON CONFLICT DO NOTHING",
                    (doc_id, version),
                )
        return DocumentKey(doc_id, version)


@pytest_asyncio.fixture(params=["memory", pytest.param("pgvector", marks=pytest.mark.integration)])
async def repos(request: pytest.FixtureRequest) -> AsyncIterator[Repositories]:
    if request.param == "memory":
        learning = InMemoryLearning()
        yield Repositories(InMemoryQueryLog(), learning, learning, InMemoryReview(learning))
        return
    async with isolated_schema() as schema:
        pool = await create_pool(TEST_DSN, schema=schema, limits=DbLimits(pool_max_size=8))
        try:
            await init_schema(pool)
            yield Repositories(
                PgQueryLogRepository(pool),
                PgFeedbackRepository(pool),
                PgWeightRepository(pool),
                PgReviewRepository(pool),
                pool,
            )
        finally:
            await pool.close()


def entry(query_id: str = "q1", **kwargs: Any) -> QueryLogEntry:
    base: dict[str, Any] = {
        "query_id": query_id,
        "query": "How do I roll back?",
        "in_scope": True,
        "complexity": "moderate",
        "domains": {"technical": DomainLog(status="answered", latency_ms=120, citations_used=2)},
        "confidence_level": "high",
        "conflict_status": "skipped",
        "total_ms": 900,
        "models": {"primary": 3},
        "tokens": {"input": 100, "output": 20},
    }
    return QueryLogEntry(**{**base, **kwargs})


def feedback(query_id: str = "q1", *steps: CreditStep, rating="down") -> FeedbackRecord:
    return FeedbackRecord(query_id=query_id, rating=rating, credit=CreditResult(steps=list(steps)))


def step(domain="technical", target=0.0, rate=0.1) -> CreditStep:
    return CreditStep(domain=domain, target=target, rate=rate)


# ---- query log ------------------------------------------------------------------------------


async def test_a_logged_entry_reads_back_unchanged(repos):
    await repos.logs.record(entry())
    stored = await repos.logs.get("q1")
    assert stored is not None
    assert stored.domains["technical"].citations_used == 2
    assert (stored.models, stored.tokens, stored.http_status) == (
        {"primary": 3},
        {"input": 100, "output": 20},
        200,
    )
    assert stored.conflict_status == "skipped"
    assert await repos.logs.get("unknown") is None


async def test_the_numbered_sources_of_an_answer_read_back(repos):
    sources = [
        LoggedCitation(marker=1, chunk_id="c1", doc_id="BIZ-BUD-001", version=2, domain="business"),
        LoggedCitation(
            marker=2, chunk_id="c2", doc_id="SEC-POL-009", version=1, domain="compliance"
        ),
    ]
    await repos.logs.record(entry(citations=sources))
    stored = await repos.logs.get("q1")
    assert stored is not None
    assert stored.citations == sources
    await repos.logs.record(entry("q2"))
    assert (await repos.logs.get("q2")).citations == []


async def test_the_same_query_id_again_replaces_the_entry(repos):
    await repos.logs.record(entry(total_ms=900))
    await repos.logs.record(entry(total_ms=1200, http_status=503))
    stored = await repos.logs.get("q1")
    assert (stored.total_ms, stored.http_status) == (1200, 503)


async def test_the_domains_the_routing_guard_added_are_logged(repos):
    guarded = {
        "compliance": DomainLog(status="answered", citations_used=1),
        "technical": DomainLog(status="answered", citations_used=1, secondary=True),
    }
    await repos.logs.record(entry(domains=guarded))
    await repos.logs.record(entry("q2"))
    stored = await repos.logs.get("q1")
    assert {d: log.secondary for d, log in stored.domains.items()} == {
        "compliance": False,
        "technical": True,
    }
    assert (await repos.logs.get("q2")).domains["technical"].secondary is False


async def test_unknown_tokens_stay_unknown(repos):
    await repos.logs.record(entry(tokens={"input": None, "output": None}))
    assert (await repos.logs.get("q1")).tokens == {"input": None, "output": None}


async def test_pruning_with_a_long_age_keeps_recent_entries(repos):
    await repos.logs.record(entry())
    assert await repos.logs.prune(timedelta(days=30)) == 0
    assert await repos.logs.get("q1") is not None


# ---- feedback and weights ------------------------------------------------------------


async def test_the_first_feedback_is_created_and_the_second_for_the_same_query_updated(repos):
    await repos.logs.record(entry())
    assert await repos.feedback.record(feedback("q1", step())) == "created"
    assert await repos.feedback.record(feedback("q1", step())) == "updated"


async def test_feedback_moves_the_weight_and_a_correction_reverses_the_first_credit(repos):
    await repos.logs.record(entry())
    await repos.feedback.record(feedback("q1", step(target=0.0, rate=0.2)))
    assert (await repos.weights.get_all())["technical"] == pytest.approx(0.8)
    # the user corrects the mis-click: now it is a thumbs up for the same query
    await repos.feedback.record(feedback("q1", step(target=1.0, rate=0.1), rating="up"))
    assert (await repos.weights.get_all())["technical"] == pytest.approx(1.0)
    await repos.feedback.record(feedback("q1", rating="up"))  # and now without any credit
    assert (await repos.weights.get_all())["technical"] == pytest.approx(1.0)


async def test_weights_start_at_one_and_never_leave_their_range(repos):
    assert await repos.weights.get_all() == {"technical": 1.0, "business": 1.0, "compliance": 1.0}
    for _ in range(40):
        await repos.weights.apply([step(target=0.0, rate=0.5)])
    assert (await repos.weights.get_all())["technical"] == pytest.approx(0.2)
    await repos.weights.apply([step(target=1.0, rate=0.5)])
    assert (await repos.weights.get_all())["technical"] <= 1.0


async def test_apply_returns_the_weights_afterwards(repos):
    after = await repos.weights.apply([step("business", 0.0, 0.2), step("technical", 0.5, 0.2)])
    assert after["business"] == pytest.approx(0.8)
    assert after["technical"] == pytest.approx(0.9)


async def test_fifty_concurrent_feedbacks_lose_no_update(repos):
    for n in range(50):
        await repos.logs.record(entry(f"c{n}"))
    outcomes = await asyncio.gather(
        *(repos.feedback.record(feedback(f"c{n}", step(target=0.5, rate=0.1))) for n in range(50))
    )
    assert set(outcomes) == {"created"}
    expected = 1.0
    for _ in range(50):
        expected = ema_step(expected, 0.5, 0.1)
    assert (await repos.weights.get_all())["technical"] == pytest.approx(expected, abs=1e-6)


async def test_concurrent_feedback_on_several_domains_does_not_deadlock(repos):
    for n in range(20):
        await repos.logs.record(entry(f"d{n}"))
    both = [step("technical", 0.5, 0.1), step("compliance", 0.5, 0.1)]
    reverse = list(reversed(both))
    await asyncio.wait_for(
        asyncio.gather(
            *(
                repos.feedback.record(feedback(f"d{n}", *(both if n % 2 else reverse)))
                for n in range(20)
            )
        ),
        timeout=20,
    )
    weights = await repos.weights.get_all()
    assert weights["technical"] == pytest.approx(weights["compliance"])


@pytest.mark.integration
async def test_a_database_that_still_holds_the_old_routing_tables_and_credits_keeps_working():
    old_credit = (
        '{"steps": [{"domain": "technical", "target": 0.0, "rate": 0.2}], '
        '"bias": [{"domain": "business", "step": 0.1}], '
        '"memory": [{"question": "how many reviewers", "domain": "business"}]}'
    )
    async with isolated_schema() as schema:
        pool = await create_pool(TEST_DSN, schema=schema)
        try:
            await init_schema(pool)
            async with pool.connection() as conn:  # what an earlier version left behind
                await conn.execute(
                    "CREATE TABLE routing_memory (question text, domain text, votes integer)"
                )
                await conn.execute(
                    "CREATE TABLE routing_feedback (domain text, missing_count integer, b float8)"
                )
                await conn.execute(
                    "ALTER TABLE query_log ADD COLUMN added_by_feedback jsonb NOT NULL DEFAULT '[]'"
                )
            await init_schema(pool)  # leaves the old tables alone and does not fail on them
            logs, feedbacks = PgQueryLogRepository(pool), PgFeedbackRepository(pool)
            await logs.record(entry())
            async with pool.connection() as conn:
                await conn.execute(
                    "INSERT INTO feedback (query_id, rating, credit) VALUES ('q1', -1, %s::jsonb)",
                    (old_credit,),
                )
                await conn.execute("UPDATE agent_weights SET weight = 0.8 WHERE domain='technical'")
            # a new feedback for the same query reverses the old steps and ignores its routing keys
            assert await feedbacks.record(feedback("q1", rating="up")) == "updated"
            assert (await PgWeightRepository(pool).get_all())["technical"] == pytest.approx(1.0)
        finally:
            await pool.close()


@pytest.mark.integration
async def test_the_weight_range_of_the_policy_is_kept_by_the_database_updates():
    narrow = LearningPolicy(weight_min=0.5, weight_max=0.9)
    async with isolated_schema() as schema:
        pool = await create_pool(TEST_DSN, schema=schema)
        try:
            await init_schema(pool)
            weights = PgWeightRepository(pool, narrow)
            for _ in range(20):
                await weights.apply([step(target=0.0, rate=0.5)])
            assert (await weights.get_all())["technical"] == pytest.approx(0.5)
            for _ in range(20):
                await weights.apply([step(target=1.0, rate=0.5)])
            assert (await weights.get_all())["technical"] == pytest.approx(0.9)
        finally:
            await pool.close()


@pytest.mark.integration
async def test_a_database_made_when_the_weight_range_was_fixed_is_upgraded_in_place():
    async with isolated_schema() as schema:
        pool = await create_pool(TEST_DSN, schema=schema)
        try:
            await init_schema(pool)
            async with pool.connection() as conn:
                await conn.execute(
                    "ALTER TABLE agent_weights DROP CONSTRAINT agent_weights_in_unit_range"
                )
                await conn.execute(
                    "ALTER TABLE agent_weights ADD CONSTRAINT agent_weights_weight_check "
                    "CHECK (weight BETWEEN 0.2 AND 1.0)"
                )
                await conn.execute("ALTER TABLE feedback DROP COLUMN flags")
                await conn.execute("ALTER TABLE query_log DROP COLUMN citations")
            await init_schema(pool)
            await PgWeightRepository(pool, LearningPolicy(weight_min=0.0)).apply(
                [step(target=0.0, rate=0.99)]
            )
            await PgQueryLogRepository(pool).record(entry(citations=[]))
            assert (await PgWeightRepository(pool).get_all())["technical"] < 0.2
            async with pool.connection() as conn:
                with pytest.raises(psycopg.errors.CheckViolation):
                    await conn.execute("UPDATE agent_weights SET weight = 1.5")
        finally:
            await pool.close()


# ---- document weights -------------------------------------------------------------------------


def document_step(key: DocumentKey, target=0.0, rate=0.2) -> CreditStep:
    return CreditStep.for_document(key, target, rate)


async def test_document_weights_are_absent_until_learned_and_move_like_domain_weights(repos):
    key = await repos.have_document("BIZ-BUD-001", 2)
    assert await repos.weights.get_documents() == {}
    await repos.weights.apply([document_step(key)])
    assert (await repos.weights.get_documents())[key] == pytest.approx(0.8)
    assert (await repos.weights.get_all())[
        "business"
    ] == 1.0  # a document step leaves domains alone
    for _ in range(40):
        await repos.weights.apply([document_step(key, rate=0.5)])
    assert (await repos.weights.get_documents())[key] == pytest.approx(0.2)  # the range holds


async def test_a_correction_reverses_the_document_step_it_applied(repos):
    key = await repos.have_document("BIZ-BUD-001", 2)
    await repos.logs.record(entry())
    await repos.feedback.record(feedback("q1", document_step(key)))
    assert (await repos.weights.get_documents())[key] == pytest.approx(0.8)
    await repos.feedback.record(feedback("q1", rating="up"))
    assert (await repos.weights.get_documents())[key] == pytest.approx(1.0)


async def test_documents_and_domains_in_one_feedback_apply_together(repos):
    key = await repos.have_document("TECH-DEP-001")
    await repos.logs.record(entry())
    await repos.feedback.record(feedback("q1", step(rate=0.2), document_step(key, target=0.5)))
    assert (await repos.weights.get_all())["technical"] == pytest.approx(0.8)
    assert (await repos.weights.get_documents())[key] == pytest.approx(0.9)


async def test_a_new_version_of_a_document_starts_at_full_reliability(repos):
    old = await repos.have_document("BIZ-BUD-001", 1)
    new = await repos.have_document("BIZ-BUD-001", 2)
    await repos.weights.apply([document_step(old)])
    weights = await repos.weights.get_documents()
    assert new not in weights
    assert weights[old] == pytest.approx(0.8)


@pytest.mark.integration
async def test_a_step_on_a_document_that_does_not_exist_changes_nothing():
    async with isolated_schema() as schema:
        pool = await create_pool(TEST_DSN, schema=schema)
        try:
            await init_schema(pool)
            weights = PgWeightRepository(pool)
            await weights.apply([document_step(DocumentKey("GONE-001", 1))])
            assert await weights.get_documents() == {}
        finally:
            await pool.close()


@pytest.mark.integration
async def test_deleting_a_document_removes_its_weight_but_retiring_it_keeps_it():
    async with isolated_schema() as schema:
        pool = await create_pool(TEST_DSN, schema=schema)
        try:
            await init_schema(pool)
            weights = PgWeightRepository(pool)
            keys = []
            async with pool.connection() as conn:
                for doc_id in ("KEEP-001", "DROP-001"):
                    await conn.execute(
                        "INSERT INTO documents (doc_id, version, domain, title) "
                        "VALUES (%s, 1, 'technical', 't')",
                        (doc_id,),
                    )
                    keys.append(DocumentKey(doc_id, 1))
            await weights.apply([document_step(key) for key in keys])
            async with pool.connection() as conn:
                await conn.execute(
                    "UPDATE documents SET status = 'retired' WHERE doc_id = 'KEEP-001'"
                )
                await conn.execute("DELETE FROM documents WHERE doc_id = 'DROP-001'")
            assert set(await weights.get_documents()) == {DocumentKey("KEEP-001", 1)}
        finally:
            await pool.close()


@pytest.mark.integration
async def test_a_database_without_document_weights_gets_the_table_and_the_review_column():
    async with isolated_schema() as schema:
        pool = await create_pool(TEST_DSN, schema=schema)
        try:
            await init_schema(pool)
            async with pool.connection() as conn:
                await conn.execute("DROP TABLE document_weights")
                await conn.execute("DROP TABLE weight_changes")
                await conn.execute("ALTER TABLE feedback DROP COLUMN reviewed_at")
            await init_schema(pool)
            assert await PgWeightRepository(pool).get_documents() == {}
            assert await PgReviewRepository(pool).negative_feedback() == []
        finally:
            await pool.close()


# ---- what the offline review reads and writes -------------------------------------------------


def blamed(key: DocumentKey) -> ResolvedFlag:
    return ResolvedFlag(
        flag="incorrect", marker=1, doc_id=key.doc_id, version=key.version, domain="technical"
    )


async def test_the_review_reads_only_thumbs_down_that_nobody_reviewed(repos):
    key = await repos.have_document("TECH-DEP-001")
    for query_id in ("a", "b", "c"):
        await repos.logs.record(entry(query_id))
    await repos.feedback.record(
        FeedbackRecord(
            query_id="a", rating="down", flags=[blamed(key)], comment="old", credit=CreditResult()
        )
    )
    await repos.feedback.record(feedback("b", rating="up"))
    await repos.feedback.record(feedback("c"))
    unreviewed = await repos.review.negative_feedback()
    assert [f.query_id for f in unreviewed] == ["a", "c"]
    first = unreviewed[0]
    assert (first.comment, [f.flag for f in first.flags], first.flags[0].document) == (
        "old",
        ["incorrect"],
        key,
    )


async def test_applying_a_review_moves_the_weights_marks_the_feedback_and_keeps_an_audit(repos):
    key = await repos.have_document("TECH-DEP-001")
    await repos.logs.record(entry("a"))
    await repos.feedback.record(feedback("a"))
    reviewed_change = WeightChange(
        steps=(document_step(key), document_step(key)),
        evidence=2,
        query_ids=("a", "b"),
        note="two reports",
    )
    domain_change = WeightChange(
        steps=(step(rate=0.2),), evidence=2, query_ids=("a", "b"), note="two reports"
    )
    await repos.review.apply([reviewed_change, domain_change], ["a"])
    assert (await repos.weights.get_documents())[key] == pytest.approx(0.64)
    assert (await repos.weights.get_all())["technical"] == pytest.approx(0.8)
    assert await repos.review.negative_feedback() == []  # reviewed once, not counted again
    await repos.feedback.record(feedback("a"))  # the user corrects it: it is news again
    assert [f.query_id for f in await repos.review.negative_feedback()] == ["a"]


@pytest.mark.integration
async def test_every_applied_weight_leaves_an_audit_row_with_before_and_after():
    async with isolated_schema() as schema:
        pool = await create_pool(TEST_DSN, schema=schema)
        try:
            await init_schema(pool)
            key = DocumentKey("TECH-DEP-001", 1)
            async with pool.connection() as conn:
                await conn.execute(
                    "INSERT INTO documents (doc_id, version, domain, title) "
                    "VALUES ('TECH-DEP-001', 1, 'technical', 't')"
                )
            await PgReviewRepository(pool).apply(
                [
                    WeightChange(
                        steps=(document_step(key),) * 2, evidence=2, query_ids=("a", "b"), note="n"
                    ),
                    WeightChange(steps=(step(),), evidence=3, query_ids=("c",), note="n"),
                ],
                [],
            )
            async with pool.connection() as conn:
                rows = await (
                    await conn.execute(
                        "SELECT kind, domain, doc_id, version, before, after, evidence, "
                        "query_ids, note FROM weight_changes ORDER BY kind"
                    )
                ).fetchall()
        finally:
            await pool.close()
    assert [(r["kind"], r["domain"], r["doc_id"], r["evidence"]) for r in rows] == [
        ("document", None, "TECH-DEP-001", 2),
        ("domain", "technical", None, 3),
    ]
    assert (rows[0]["before"], rows[0]["after"]) == (1.0, pytest.approx(0.64))
    assert (rows[1]["before"], rows[1]["after"]) == (1.0, pytest.approx(0.9))
    assert rows[0]["query_ids"] == ["a", "b"]
    assert rows[0]["note"] == "n"
