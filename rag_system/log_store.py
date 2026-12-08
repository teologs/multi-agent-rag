"""Persistence of the query log, feedback, reliability weights, routing bias and metrics.

Each repository is a narrow Protocol (so callers depend only on what they use) with a Postgres
implementation here and an in-memory one for tests; both pass the same contract suite.

Concurrency rules, enforced in SQL so no application-side lock is needed:

- Weight updates are single ``UPDATE`` statements, so two concurrent feedbacks never lose an
  update. Statements of one transaction run in domain order, so two transactions cannot
  deadlock on the weight rows.
- Feedback for one query is serialised by an advisory lock on the query id: the previous
  credit of a corrected feedback is reversed exactly once.
"""

import logging
from collections.abc import Mapping, Sequence
from datetime import timedelta
from typing import Any, Literal, Protocol

import psycopg
from psycopg import AsyncConnection
from psycopg.types.json import Jsonb

from rag_system.db import ConnectionSource
from rag_system.errors import KnowledgeBaseUnavailable
from rag_system.learning import BIAS_STEP, WEIGHT_MAX, WEIGHT_MIN
from rag_system.records import (
    ConflictDetectorMetrics,
    CreditResult,
    CreditStep,
    DomainMetrics,
    FeedbackOutcome,
    FeedbackRecord,
    MetricsReport,
    QueryLogEntry,
)

logger = logging.getLogger(__name__)

Since = Literal["24h", "7d", "all"]
_SINCE_INTERVAL: dict[str, str | None] = {"24h": "24 hours", "7d": "7 days", "all": None}
_RATING = {"up": 1, "down": -1}


class QueryLogWriter(Protocol):
    """The write side of the log: all that answering a question needs."""

    async def record(self, entry: QueryLogEntry) -> None:
        """Store an entry; the same ``query_id`` again replaces it (a retry is an upsert)."""
        ...


class QueryLogRepository(QueryLogWriter, Protocol):
    """The log of every query, readable and prunable."""

    async def get(self, query_id: str) -> QueryLogEntry | None:
        """One entry, or None."""
        ...

    async def prune(self, older_than: timedelta) -> int:
        """Delete entries (and their feedback) older than the age; returns how many."""
        ...


class FeedbackRepository(Protocol):
    """Feedback with its credit, applied to the weights and the routing bias atomically."""

    async def record(self, feedback: FeedbackRecord) -> FeedbackOutcome:
        """Store the feedback; a second one for the same query replaces the first.

        In one transaction: reverse the previous credit (if any), store the new feedback and
        apply its weight steps and routing bias.
        """
        ...


class WeightReader(Protocol):
    """The read side of the weights: all that answering a question needs."""

    async def get_all(self) -> dict[str, float]:
        """Every domain's weight."""
        ...


class WeightRepository(WeightReader, Protocol):
    """Reliability weight per domain, readable and updatable."""

    async def apply(self, steps: Sequence[CreditStep]) -> dict[str, float]:
        """Apply steps atomically (in SQL); returns the weights afterwards."""
        ...


class RoutingFeedbackRepository(Protocol):
    """How often users reported a missing domain, as a bias in ``0..1``."""

    async def get_all(self) -> dict[str, float]:
        """The bias of every domain."""
        ...


class MetricsRepository(Protocol):
    """Performance numbers computed from the log."""

    async def report(self, since: Since, fallback_models: Sequence[str] = ()) -> MetricsReport:
        """The report for the period; ``fallback_models`` are the names that count as fallback."""
        ...


def _translate(exc: psycopg.OperationalError) -> KnowledgeBaseUnavailable:
    return KnowledgeBaseUnavailable("The database is unavailable.")


_APPLY_STEP = """
    UPDATE agent_weights SET
        weight = GREATEST(%(lo)s, LEAST(%(hi)s, (1 - %(rate)s) * weight + %(rate)s * %(target)s)),
        n_updates = n_updates + 1, updated_at = now()
    WHERE domain = %(domain)s
"""

_UNDO_STEP = """
    UPDATE agent_weights SET
        weight = GREATEST(%(lo)s, LEAST(%(hi)s, (weight - %(rate)s * %(target)s) / (1 - %(rate)s))),
        n_updates = GREATEST(n_updates - 1, 0), updated_at = now()
    WHERE domain = %(domain)s
"""


async def _apply_steps(
    conn: AsyncConnection[Any], steps: Sequence[CreditStep], *, undo: bool = False
) -> None:
    """Run credit steps in domain order (a fixed lock order prevents deadlocks)."""
    for step in sorted(steps, key=lambda s: s.domain):
        await conn.execute(
            "INSERT INTO agent_weights (domain) VALUES (%s) ON CONFLICT DO NOTHING", (step.domain,)
        )
        await conn.execute(
            _UNDO_STEP if undo else _APPLY_STEP,
            {
                "rate": step.rate,
                "target": step.target,
                "domain": step.domain,
                "lo": WEIGHT_MIN,
                "hi": WEIGHT_MAX,
            },
        )


async def _adjust_bias(
    conn: AsyncConnection[Any], domains: Sequence[str], *, undo: bool = False
) -> None:
    sign = -1 if undo else 1
    for domain in sorted(domains):
        await conn.execute(
            """
            INSERT INTO routing_feedback (domain, missing_count, bias)
            VALUES (%(domain)s, GREATEST(%(sign)s, 0), GREATEST(0, LEAST(1, %(step)s)))
            ON CONFLICT (domain) DO UPDATE SET
                missing_count = GREATEST(routing_feedback.missing_count + %(sign)s, 0),
                bias = GREATEST(0, LEAST(1, routing_feedback.bias + %(step)s)),
                updated_at = now()
            """,
            {"domain": domain, "sign": sign, "step": sign * BIAS_STEP},
        )


class _PgRepository:
    def __init__(self, connections: ConnectionSource) -> None:
        self._connections = connections


class PgQueryLogRepository(_PgRepository):
    """The query log in Postgres."""

    async def record(self, entry: QueryLogEntry) -> None:
        """Insert or replace one entry."""
        try:
            async with self._connections.connection() as conn:
                await conn.execute(
                    """
                    INSERT INTO query_log
                        (query_id, query, in_scope, classification_fallback, complexity,
                         domains, confidence_level, conflict_status, total_ms, models, tokens,
                         preset, http_status)
                    VALUES (%(query_id)s, %(query)s, %(in_scope)s, %(fallback)s, %(complexity)s,
                            %(domains)s, %(level)s, %(conflict)s, %(total_ms)s, %(models)s,
                            %(tokens)s, %(preset)s, %(http_status)s)
                    ON CONFLICT (query_id) DO UPDATE SET
                        query = EXCLUDED.query, in_scope = EXCLUDED.in_scope,
                        classification_fallback = EXCLUDED.classification_fallback,
                        complexity = EXCLUDED.complexity, domains = EXCLUDED.domains,
                        confidence_level = EXCLUDED.confidence_level,
                        conflict_status = EXCLUDED.conflict_status,
                        total_ms = EXCLUDED.total_ms, models = EXCLUDED.models,
                        tokens = EXCLUDED.tokens, preset = EXCLUDED.preset,
                        http_status = EXCLUDED.http_status
                    """,
                    {
                        "query_id": entry.query_id,
                        "query": entry.query,
                        "in_scope": entry.in_scope,
                        "fallback": entry.classification_fallback,
                        "complexity": entry.complexity,
                        "domains": Jsonb({d: v.model_dump() for d, v in entry.domains.items()}),
                        "level": entry.confidence_level,
                        "conflict": entry.conflict_status,
                        "total_ms": entry.total_ms,
                        "models": Jsonb(entry.models),
                        "tokens": Jsonb(entry.tokens),
                        "preset": entry.preset,
                        "http_status": entry.http_status,
                    },
                )
        except psycopg.OperationalError as exc:
            raise _translate(exc) from exc

    async def get(self, query_id: str) -> QueryLogEntry | None:
        """One entry, or None."""
        try:
            async with self._connections.connection() as conn:
                cur = await conn.execute("SELECT * FROM query_log WHERE query_id = %s", (query_id,))
                row = await cur.fetchone()
        except psycopg.OperationalError as exc:
            raise _translate(exc) from exc
        if row is None:
            return None
        return QueryLogEntry(
            query_id=row["query_id"],
            created_at=row["created_at"],
            query=row["query"],
            in_scope=row["in_scope"],
            classification_fallback=row["classification_fallback"],
            complexity=row["complexity"],
            domains=row["domains"],
            confidence_level=row["confidence_level"],
            conflict_status=row["conflict_status"],
            total_ms=row["total_ms"],
            models=row["models"],
            tokens=row["tokens"] or {"input": None, "output": None},
            preset=row["preset"],
            http_status=row["http_status"],
        )

    async def prune(self, older_than: timedelta) -> int:
        """Delete entries older than ``older_than`` (feedback goes with them)."""
        try:
            async with self._connections.connection() as conn:
                cur = await conn.execute(
                    "DELETE FROM query_log WHERE created_at < now() - %s", (older_than,)
                )
                deleted: int = cur.rowcount
                return deleted
        except psycopg.OperationalError as exc:
            raise _translate(exc) from exc


class PgWeightRepository(_PgRepository):
    """Reliability weights in Postgres."""

    async def get_all(self) -> dict[str, float]:
        """Every stored weight."""
        try:
            async with self._connections.connection() as conn:
                cur = await conn.execute("SELECT domain, weight FROM agent_weights")
                return {r["domain"]: float(r["weight"]) for r in await cur.fetchall()}
        except psycopg.OperationalError as exc:
            raise _translate(exc) from exc

    async def apply(self, steps: Sequence[CreditStep]) -> dict[str, float]:
        """Apply the steps in one transaction; returns every weight afterwards."""
        try:
            async with self._connections.connection() as conn, conn.transaction():
                await _apply_steps(conn, steps)
        except psycopg.OperationalError as exc:
            raise _translate(exc) from exc
        return await self.get_all()


class PgRoutingFeedbackRepository(_PgRepository):
    """Routing bias in Postgres."""

    async def get_all(self) -> dict[str, float]:
        """The bias of every domain."""
        try:
            async with self._connections.connection() as conn:
                cur = await conn.execute("SELECT domain, bias FROM routing_feedback")
                return {r["domain"]: float(r["bias"]) for r in await cur.fetchall()}
        except psycopg.OperationalError as exc:
            raise _translate(exc) from exc


class PgFeedbackRepository(_PgRepository):
    """Feedback in Postgres; one transaction covers the row, the weights and the routing bias."""

    async def record(self, feedback: FeedbackRecord) -> FeedbackOutcome:
        """Store the feedback, reversing the credit of an earlier one for the same query."""
        try:
            async with self._connections.connection() as conn, conn.transaction():
                await conn.execute(
                    "SELECT pg_advisory_xact_lock(hashtext(%s))", (feedback.query_id,)
                )
                cur = await conn.execute(
                    "SELECT credit FROM feedback WHERE query_id = %s", (feedback.query_id,)
                )
                previous = await cur.fetchone()
                await conn.execute(
                    """
                    INSERT INTO feedback
                        (query_id, rating, domain_verdicts, missing_domains, comment, credit)
                    VALUES (%(query_id)s, %(rating)s, %(verdicts)s, %(missing)s, %(comment)s,
                            %(credit)s)
                    ON CONFLICT (query_id) DO UPDATE SET
                        rating = EXCLUDED.rating, domain_verdicts = EXCLUDED.domain_verdicts,
                        missing_domains = EXCLUDED.missing_domains, comment = EXCLUDED.comment,
                        credit = EXCLUDED.credit, updated_at = now()
                    """,
                    {
                        "query_id": feedback.query_id,
                        "rating": _RATING[feedback.rating],
                        "verdicts": Jsonb(feedback.domain_verdicts),
                        "missing": feedback.missing_domains,
                        "comment": feedback.comment,
                        "credit": Jsonb(feedback.credit.model_dump()),
                    },
                )
                if previous is not None:
                    old = CreditResult.model_validate(previous["credit"])
                    await _apply_steps(conn, old.steps, undo=True)
                    await _adjust_bias(conn, old.missing_domains, undo=True)
                await _apply_steps(conn, feedback.credit.steps)
                await _adjust_bias(conn, feedback.credit.missing_domains)
        except psycopg.OperationalError as exc:
            raise _translate(exc) from exc
        return "updated" if previous is not None else "created"


_METRIC_DOMAINS = """
    SELECT d.key AS domain, d.value AS log, q.query_id, q.created_at
    FROM query_log q, jsonb_each(q.domains) d
    WHERE {window}
"""


def _window(since: str) -> tuple[str, dict[str, Any]]:
    """The ``WHERE`` fragment for a period; ``since`` comes from a fixed allow-list."""
    interval = _SINCE_INTERVAL[since]  # a KeyError here means a caller bypassed validation
    if interval is None:
        return "TRUE", {}
    return "q.created_at >= now() - %(interval)s::interval", {"interval": interval}


class PgMetricsRepository(_PgRepository):
    """Metrics as SQL aggregates over ``query_log`` (and feedback, weights, escalations)."""

    async def report(self, since: Since, fallback_models: Sequence[str] = ()) -> MetricsReport:
        """The numbers for the period; an empty log gives zeros."""
        window, params = _window(since)
        try:
            async with self._connections.connection() as conn:
                overall = await self._overall(conn, window, params, list(fallback_models))
                domains = await self._domains(conn, window, params)
        except psycopg.OperationalError as exc:
            raise _translate(exc) from exc
        return MetricsReport(since=since, domains=domains, **overall)

    @staticmethod
    async def _overall(
        conn: AsyncConnection[Any], window: str, params: dict[str, Any], fallbacks: list[str]
    ) -> dict[str, Any]:
        cur = await conn.execute(
            f"""
            SELECT
                count(*) AS queries,
                coalesce(avg(q.in_scope::int), 0) AS in_scope_rate,
                coalesce(
                    avg(CASE WHEN q.in_scope THEN (EXISTS (
                        SELECT 1 FROM jsonb_each(q.domains) d
                        WHERE d.value ->> 'status' = 'answered'))::int END), 0
                ) AS answered_rate,
                coalesce(avg(q.classification_fallback::int), 0) AS fallback_rate,
                coalesce(percentile_cont(0.5) WITHIN GROUP (ORDER BY q.total_ms), 0) AS p50,
                coalesce(percentile_cont(0.95) WITHIN GROUP (ORDER BY q.total_ms), 0) AS p95,
                count(*) FILTER (WHERE q.http_status = 503) AS http_503,
                count(*) FILTER (WHERE q.http_status = 504) AS http_504,
                coalesce(avg((EXISTS (
                    SELECT 1 FROM jsonb_object_keys(q.models) k, unnest(%(fallbacks)s::text[]) f
                    WHERE k = f OR k LIKE f || '-%%'))::int), 0) AS fallback_model_rate,
                coalesce(sum((q.tokens ->> 'input')::bigint), 0) AS input_tokens,
                coalesce(sum((q.tokens ->> 'output')::bigint), 0) AS output_tokens,
                count(*) FILTER (WHERE q.conflict_status = 'ok') AS runs,
                count(*) FILTER (WHERE q.conflict_status = 'skipped') AS skipped,
                count(*) FILTER (WHERE q.conflict_status = 'failed') AS failed
            FROM query_log q WHERE {window}
            """,  # noqa: S608 - the window comes from a fixed allow-list, values are bound
            {**params, "fallbacks": fallbacks},
        )
        row = await cur.fetchone()
        if row is None:  # an aggregate query always returns one row
            raise RuntimeError("the metrics query returned no row")
        return {
            "queries": row["queries"],
            "in_scope_rate": float(row["in_scope_rate"]),
            "answered_rate": float(row["answered_rate"]),
            "classification_fallback_rate": float(row["fallback_rate"]),
            "latency_p50_ms": float(row["p50"]),
            "latency_p95_ms": float(row["p95"]),
            "http_503": row["http_503"],
            "http_504": row["http_504"],
            "fallback_model_rate": float(row["fallback_model_rate"]),
            "total_input_tokens": int(row["input_tokens"]),
            "total_output_tokens": int(row["output_tokens"]),
            "conflict_detector": ConflictDetectorMetrics(
                runs=row["runs"], skipped=row["skipped"], failed=row["failed"]
            ),
        }

    @staticmethod
    async def _domains(
        conn: AsyncConnection[Any], window: str, params: dict[str, Any]
    ) -> dict[str, DomainMetrics]:
        cur = await conn.execute(
            f"""
            WITH routed AS ({_METRIC_DOMAINS.format(window=window)})
            SELECT r.domain,
                count(*) AS routed,
                avg((r.log ->> 'status' = 'answered')::int) AS answered,
                avg((r.log ->> 'status' = 'no_evidence')::int) AS no_evidence,
                avg((r.log ->> 'status' = 'error')::int) AS error,
                avg((r.log ->> 'status' = 'timeout')::int) AS timeout,
                coalesce(percentile_cont(0.5) WITHIN GROUP
                    (ORDER BY (r.log ->> 'latency_ms')::float), 0) AS p50,
                coalesce(percentile_cont(0.95) WITHIN GROUP
                    (ORDER BY (r.log ->> 'latency_ms')::float), 0) AS p95,
                coalesce(avg((r.log ->> 'confidence')::float), 0) AS confidence,
                avg((EXISTS (SELECT 1 FROM escalations e
                             WHERE e.query_id = r.query_id AND e.domain = r.domain))::int)
                    AS escalation_rate,
                count(*) FILTER (WHERE f.rating = 1) AS up,
                count(*) FILTER (WHERE f.rating = -1) AS down
            FROM routed r LEFT JOIN feedback f USING (query_id)
            GROUP BY r.domain
            """,  # noqa: S608 - the window comes from a fixed allow-list, values are bound
            params,
        )
        found = {row["domain"]: row for row in await cur.fetchall()}
        weights = await conn.execute("SELECT domain, weight FROM agent_weights")
        current = {r["domain"]: float(r["weight"]) for r in await weights.fetchall()}
        names = sorted(set(found) | set(current))
        out: dict[str, DomainMetrics] = {}
        for name in names:
            row = found.get(name)
            out[name] = DomainMetrics(
                routed=row["routed"] if row else 0,
                answered_rate=float(row["answered"] or 0) if row else 0.0,
                no_evidence_rate=float(row["no_evidence"] or 0) if row else 0.0,
                error_rate=float(row["error"] or 0) if row else 0.0,
                timeout_rate=float(row["timeout"] or 0) if row else 0.0,
                latency_p50_ms=float(row["p50"]) if row else 0.0,
                latency_p95_ms=float(row["p95"]) if row else 0.0,
                average_confidence=float(row["confidence"]) if row else 0.0,
                escalation_rate=float(row["escalation_rate"] or 0) if row else 0.0,
                feedback_up=row["up"] if row else 0,
                feedback_down=row["down"] if row else 0,
                weight=current.get(name, 1.0),
            )
        return out


def describe(weights: Mapping[str, float]) -> str:
    """A short text of the weights, for logs."""
    return ", ".join(f"{d}={w:.2f}" for d, w in sorted(weights.items()))
