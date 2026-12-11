"""The metrics numbers on a seeded log: every figure is computed by hand below."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import pytest
import pytest_asyncio
from psycopg.types.json import Jsonb

from rag_system.db import create_pool, init_schema
from rag_system.log_store import (
    PgFeedbackRepository,
    PgMetricsRepository,
    PgQueryLogRepository,
)
from rag_system.query_log import QueryLogger
from rag_system.records import (
    CreditResult,
    DomainLog,
    FeedbackRecord,
    QueryLogEntry,
    ResolvedFlag,
)
from tests.conftest import TEST_DSN, isolated_schema

pytestmark = pytest.mark.integration

NO_TOKENS: dict[str, int | None] = {"input": None, "output": None}


def log(query_id, domains=None, **kwargs) -> QueryLogEntry:
    kwargs.setdefault("tokens", NO_TOKENS)
    return QueryLogEntry(
        query_id=query_id, query="q", in_scope=bool(domains), domains=domains or {}, **kwargs
    )


def d(status, latency=None, confidence=None, cited=0) -> DomainLog:
    return DomainLog(status=status, latency_ms=latency, confidence=confidence, citations_used=cited)


ENTRIES = [
    log(
        "q1",
        {"technical": d("answered", 100, 0.9, 2), "compliance": d("answered", 300, 0.5, 1)},
        total_ms=1000,
        models={"primary-2025-01-01": 3},
        fallback_calls=0,
        tokens={"input": 100, "output": 50},
        conflict_status="ok",
        confidence_level="medium",
    ),
    log(
        "q2",
        {"technical": d("no_evidence", 200, 0.0), "business": d("timeout", 500)},
        total_ms=2000,
        models={"fallback-model-2025-01-01": 2},
        fallback_calls=2,
        tokens={"input": 10, "output": 5},
        classification_fallback=True,
        conflict_status="skipped",
    ),
    log("q3", total_ms=50),
    log(
        "q4",
        {"technical": d("error", 50)},
        total_ms=3000,
        http_status=503,
        conflict_status="failed",
    ),
    log("q5", total_ms=60000, http_status=504),
    log(
        "q6",
        {"technical": d("answered", 400, 0.8, 1)},
        total_ms=500,
        conflict_status="ok",
    ),
]


@pytest_asyncio.fixture
async def seeded() -> AsyncIterator[PgMetricsRepository]:
    async with isolated_schema() as schema:
        pool = await create_pool(TEST_DSN, schema=schema)
        try:
            await init_schema(pool)
            logs = PgQueryLogRepository(pool)
            for entry in ENTRIES:
                await logs.record(entry)
            async with pool.connection() as conn:
                await conn.execute(
                    "UPDATE query_log SET created_at = now() - interval '10 days' "
                    "WHERE query_id = 'q6'"
                )
                await conn.execute(
                    "INSERT INTO escalations (query_id, domain, reason) "
                    "VALUES ('q2', 'technical', 'no_evidence')"
                )
                await conn.execute(
                    "UPDATE agent_weights SET weight = 0.6 WHERE domain = 'business'"
                )
            feedback = PgFeedbackRepository(pool)
            await feedback.record(FeedbackRecord(query_id="q1", rating="up", credit=CreditResult()))
            await feedback.record(
                FeedbackRecord(query_id="q2", rating="down", credit=CreditResult())
            )
            yield PgMetricsRepository(pool)
        finally:
            await pool.close()


async def test_every_overall_number_over_all_time(seeded):
    report = await seeded.report("all")
    assert report.since == "all"
    assert report.queries == 6
    assert report.in_scope_rate == pytest.approx(4 / 6)
    assert report.answered_rate == pytest.approx(2 / 4)  # q1 and q6 of the in-scope queries
    assert report.classification_fallback_rate == pytest.approx(1 / 6)
    assert report.latency_p50_ms == pytest.approx(1500)  # 50 500 1000 2000 3000 60000
    assert report.latency_p95_ms == pytest.approx(45750)
    assert (report.http_503, report.http_504) == (1, 1)
    assert report.fallback_model_rate == pytest.approx(1 / 6)
    assert (report.total_input_tokens, report.total_output_tokens) == (110, 55)
    assert report.conflict_detector.model_dump() == {"runs": 2, "skipped": 1, "failed": 1}


async def test_every_domain_number_over_all_time(seeded):
    report = await seeded.report("all")
    technical = report.domains["technical"]
    assert technical.routed == 4
    assert technical.answered_rate == pytest.approx(0.5)
    assert technical.no_evidence_rate == pytest.approx(0.25)
    assert technical.error_rate == pytest.approx(0.25)
    assert technical.timeout_rate == 0
    assert technical.latency_p50_ms == pytest.approx(150)  # 50 100 200 400
    assert technical.latency_p95_ms == pytest.approx(370)
    assert technical.average_confidence == pytest.approx((0.9 + 0.0 + 0.8) / 3)
    assert technical.escalation_rate == pytest.approx(0.25)
    assert (technical.feedback_up, technical.feedback_down) == (1, 1)
    assert technical.weight == 1.0
    compliance = report.domains["compliance"]
    assert (compliance.routed, compliance.answered_rate, compliance.latency_p50_ms) == (1, 1.0, 300)
    assert (compliance.feedback_up, compliance.feedback_down) == (1, 0)
    assert compliance.average_confidence == pytest.approx(0.5)
    business = report.domains["business"]
    assert (business.routed, business.timeout_rate, business.weight) == (1, 1.0, pytest.approx(0.6))
    assert (business.feedback_up, business.feedback_down) == (0, 1)
    assert business.average_confidence == 0


async def test_the_period_limits_the_rows(seeded):
    day = await seeded.report("24h")
    assert day.queries == 5
    assert day.domains["technical"].routed == 3
    assert day.answered_rate == pytest.approx(1 / 3)
    week = await seeded.report("7d")
    assert week.queries == 5


async def test_a_moment_limits_the_report_to_the_queries_logged_since_then(seeded):
    before_all = datetime.now(UTC) - timedelta(days=30)
    everything = await seeded.report(before_all)
    assert everything.queries == 6
    assert everything.since == before_all.isoformat()
    lately = await seeded.report(datetime.now(UTC) - timedelta(days=1))
    assert lately.queries == 5  # q6 is ten days old
    assert lately.domains["technical"].routed == 3
    nothing = await seeded.report(datetime.now(UTC) + timedelta(minutes=1))
    assert nothing.queries == 0
    assert all(m.routed == 0 for m in nothing.domains.values())


async def test_a_query_counts_as_fallback_when_any_call_was_answered_by_a_fallback(seeded):
    assert (await seeded.report("all")).fallback_model_rate == pytest.approx(1 / 6)  # q2 only


async def test_a_model_id_shared_by_two_roles_is_not_a_fallback():
    """The conflict model and the fallback model may be the same id: that alone is no fallback."""
    async with isolated_schema() as schema:
        pool = await create_pool(TEST_DSN, schema=schema)
        try:
            await init_schema(pool)
            logs = PgQueryLogRepository(pool)
            same_id = {"gpt-5.4-nano": 1, "gpt-5-nano": 4}
            await logs.record(log("a", models=same_id, fallback_calls=0))
            await logs.record(log("b", models=same_id, fallback_calls=1))
            report = await PgMetricsRepository(pool).report("all")
            stored = await logs.get("b")
        finally:
            await pool.close()
    assert report.fallback_model_rate == pytest.approx(1 / 2)
    assert stored is not None
    assert stored.fallback_calls == 1


async def test_an_empty_log_gives_zeros_not_nulls():
    async with isolated_schema() as schema:
        pool = await create_pool(TEST_DSN, schema=schema)
        try:
            await init_schema(pool)
            report = await PgMetricsRepository(pool).report("all")
        finally:
            await pool.close()
    assert report.queries == 0
    assert (report.in_scope_rate, report.latency_p95_ms, report.fallback_model_rate) == (0, 0, 0)
    assert report.conflict_detector.model_dump() == {"runs": 0, "skipped": 0, "failed": 0}
    assert set(report.domains) == {"technical", "business", "compliance"}
    assert all(m.routed == 0 and m.weight == 1.0 for m in report.domains.values())


async def test_a_timed_out_request_is_logged_with_status_504_and_a_retry_overwrites_it():
    async with isolated_schema() as schema:
        pool = await create_pool(TEST_DSN, schema=schema)
        try:
            await init_schema(pool)
            logs = PgQueryLogRepository(pool)
            await QueryLogger(logs).log_failure("slow-1", "a slow question", 504, 60000)
            stored = await logs.get("slow-1")
            assert stored is not None
            assert (stored.http_status, stored.domains, stored.total_ms) == (504, {}, 60000)
            await logs.record(log("slow-1", {"technical": d("answered")}, total_ms=900))
            again = await logs.get("slow-1")
            assert again is not None
            assert again.http_status == 200  # a retry with the same id upserts
        finally:
            await pool.close()


async def test_a_database_created_before_the_column_existed_is_upgraded_in_place():
    async with isolated_schema() as schema:
        pool = await create_pool(TEST_DSN, schema=schema)
        try:
            await init_schema(pool)
            await PgQueryLogRepository(pool).record(log("old"))
            async with pool.connection() as conn:
                await conn.execute("ALTER TABLE query_log DROP COLUMN fallback_calls")
            await init_schema(pool)
            stored = await PgQueryLogRepository(pool).get("old")
        finally:
            await pool.close()
    assert stored is not None
    assert stored.fallback_calls == 0


def flagged(flag: str, doc_id: str, domain: str, version: int = 1) -> ResolvedFlag:
    return ResolvedFlag(flag=flag, marker=1, doc_id=doc_id, version=version, domain=domain)


async def test_flagged_documents_and_comments_are_listed_for_a_human_to_review():
    wrong, irrelevant = "incorrect", "not_relevant"
    async with isolated_schema() as schema:
        pool = await create_pool(TEST_DSN, schema=schema)
        try:
            await init_schema(pool)
            logs, feedback = PgQueryLogRepository(pool), PgFeedbackRepository(pool)
            for n in range(1, 7):
                await logs.record(log(f"f{n}", {"business": d("answered", 100, 0.7, 1)}))
            plan = {
                "f1": (
                    "down",
                    [flagged(wrong, "BIZ-BUD-001", "business")],
                    "limit changed in 2026",
                ),
                "f2": ("down", [flagged(wrong, "BIZ-BUD-001", "business")], None),
                "f3": (
                    "down",
                    [
                        flagged(irrelevant, "BIZ-BUD-001", "business"),
                        flagged(wrong, "BIZ-BUD-001", "business"),  # two flags, one answer
                        flagged(irrelevant, "BIZ-TRV-002", "business"),
                    ],
                    "",
                ),
                "f4": ("down", [flagged(wrong, "BIZ-BUD-001", "business", version=2)], None),
                "f5": ("up", [], "thanks"),
            }
            for query_id, (rating, flags, comment) in plan.items():
                record = FeedbackRecord(
                    query_id=query_id,
                    rating=rating,
                    flags=flags,
                    comment=comment,
                    credit=CreditResult(),
                )
                await feedback.record(record)
            async with pool.connection() as conn:
                await conn.execute(
                    "UPDATE query_log SET created_at = now() - interval '10 days' "
                    "WHERE query_id = 'f4'"
                )
                # a row stored before the flag was renamed still counts as an incorrect flag
                await conn.execute(
                    "INSERT INTO feedback (query_id, rating, flags) VALUES ('f6', -1, %s)",
                    (
                        Jsonb(
                            [
                                {
                                    "flag": "wrong_or_outdated",
                                    "marker": 1,
                                    "doc_id": "BIZ-BUD-001",
                                    "version": 1,
                                    "domain": "business",
                                }
                            ]
                        ),
                    ),
                )
            metrics = PgMetricsRepository(pool)
            everything, lately = await metrics.report("all"), await metrics.report("24h")
        finally:
            await pool.close()
    assert [
        (f.doc_id, f.version, f.domain, f.incorrect, f.not_relevant)
        for f in everything.flagged_documents
    ] == [
        (
            "BIZ-BUD-001",
            1,
            "business",
            4,
            1,
        ),  # f1, f2, f3 incorrect and f6 (stored as wrong_or_outdated); f3 not relevant too
        ("BIZ-BUD-001", 2, "business", 1, 0),
        ("BIZ-TRV-002", 1, "business", 0, 1),
    ]
    assert [c.comment for c in everything.comments] == ["thanks", "limit changed in 2026"]
    assert [(c.query_id, c.rating) for c in everything.comments] == [("f5", "up"), ("f1", "down")]
    assert [f.version for f in lately.flagged_documents] == [1, 1]  # f4 is older than a day


async def test_a_report_without_flags_or_comments_lists_none():
    async with isolated_schema() as schema:
        pool = await create_pool(TEST_DSN, schema=schema)
        try:
            await init_schema(pool)
            report = await PgMetricsRepository(pool).report("all")
        finally:
            await pool.close()
    assert (report.flagged_documents, report.comments) == ([], [])


async def test_the_documents_the_system_trusts_less_are_listed_with_their_weights():
    async with isolated_schema() as schema:
        pool = await create_pool(TEST_DSN, schema=schema)
        try:
            await init_schema(pool)
            async with pool.connection() as conn:
                for doc_id, version, status in (
                    ("BIZ-BUD-001", 1, "retired"),
                    ("BIZ-BUD-001", 2, "active"),
                    ("BIZ-TRV-002", 1, "active"),
                ):
                    await conn.execute(
                        "INSERT INTO documents (doc_id, version, domain, title, status) "
                        "VALUES (%s, %s, 'business', 't', %s)",
                        (doc_id, version, status),
                    )
                await conn.execute(
                    "INSERT INTO document_weights (doc_id, version, weight) VALUES "
                    "('BIZ-BUD-001', 1, 0.41), ('BIZ-BUD-001', 2, 1.0), ('BIZ-TRV-002', 1, 0.8)"
                )
            report = await PgMetricsRepository(pool).report("24h")  # the weights are current state
        finally:
            await pool.close()
    listed = [(w.doc_id, w.version) for w in report.document_weights]
    assert listed == [("BIZ-BUD-001", 1), ("BIZ-TRV-002", 1)]  # the weight of 1.0 is not listed
    assert [w.weight for w in report.document_weights] == [pytest.approx(0.41), pytest.approx(0.8)]
