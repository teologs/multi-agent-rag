"""Persistence of the offline review: what it reads and what it changes.

The review reads thumbs-down feedback that nobody has reviewed yet and, when it applies a
proposal, does three things in one transaction: moves the weights, writes one audit row per
weight (before, after, how many reports, the note) and marks the feedback it used as reviewed,
so running the review again never counts the same report twice. Feedback that was corrected
after it was reviewed counts as unreviewed again.

A Protocol with a Postgres implementation here and an in-memory one for tests.
"""

from collections.abc import Sequence
from datetime import datetime
from typing import Any, Protocol

import psycopg
from psycopg import AsyncConnection
from psycopg.types.json import Jsonb

from rag_system.db import ConnectionSource
from rag_system.errors import KnowledgeBaseUnavailable
from rag_system.learning import DEFAULT_POLICY, LearningPolicy
from rag_system.log_store import apply_steps
from rag_system.records import (
    NEUTRAL_WEIGHT,
    CreditStep,
    NegativeFeedback,
    ResolvedFlag,
    WeightChange,
)

_NEGATIVE = -1  # the stored value of a thumbs-down (see ``log_store``)


class ReviewRepository(Protocol):
    """The feedback the review reads and the one write it makes."""

    async def negative_feedback(self, since: datetime | None = None) -> list[NegativeFeedback]:
        """Thumbs-downs not reviewed yet (or corrected since), oldest first.

        ``since`` leaves out feedback last changed before that moment.
        """
        ...

    async def apply(self, changes: Sequence[WeightChange], reviewed: Sequence[str]) -> None:
        """Apply the changes, write their audit rows and mark ``reviewed`` query ids, atomically."""
        ...


def _translate(exc: psycopg.OperationalError) -> KnowledgeBaseUnavailable:
    return KnowledgeBaseUnavailable("The database is unavailable.")


_WEIGHT_OF = {
    "domain": "SELECT weight FROM agent_weights WHERE domain = %(domain)s",
    "document": (
        "SELECT weight FROM document_weights WHERE doc_id = %(doc_id)s AND version = %(version)s"
    ),
}


async def _weight_of(conn: AsyncConnection[Any], step: CreditStep) -> float:
    """The stored weight a step moves (full reliability when there is no row yet)."""
    cur = await conn.execute(
        _WEIGHT_OF[step.kind],
        {"domain": step.domain, "doc_id": step.doc_id, "version": step.version},
    )
    row = await cur.fetchone()
    return float(row["weight"]) if row else NEUTRAL_WEIGHT


class PgReviewRepository:
    """The review's reads and writes in Postgres."""

    def __init__(
        self, connections: ConnectionSource, policy: LearningPolicy = DEFAULT_POLICY
    ) -> None:
        self._connections = connections
        self._policy = policy

    async def negative_feedback(self, since: datetime | None = None) -> list[NegativeFeedback]:
        """Thumbs-downs that were not reviewed since they were last changed."""
        try:
            async with self._connections.connection() as conn:
                cur = await conn.execute(
                    """
                    SELECT query_id, comment, flags, updated_at FROM feedback
                    WHERE rating = %(negative)s
                      AND (reviewed_at IS NULL OR reviewed_at < updated_at)
                      AND (%(since)s::timestamptz IS NULL OR updated_at >= %(since)s)
                    ORDER BY updated_at, query_id
                    """,
                    {"negative": _NEGATIVE, "since": since},
                )
                rows = await cur.fetchall()
        except psycopg.OperationalError as exc:
            raise _translate(exc) from exc
        return [
            NegativeFeedback(
                query_id=row["query_id"],
                comment=row["comment"],
                flags=tuple(ResolvedFlag.model_validate(f) for f in row["flags"]),
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    async def apply(self, changes: Sequence[WeightChange], reviewed: Sequence[str]) -> None:
        """Move the weights, record why, and mark the feedback as reviewed, in one transaction."""
        try:
            async with self._connections.connection() as conn, conn.transaction():
                for change in sorted(changes, key=lambda c: c.steps[0].order):
                    await self._apply_change(conn, change)
                await conn.execute(
                    "UPDATE feedback SET reviewed_at = now() WHERE query_id = ANY(%s)",
                    (list(reviewed),),
                )
        except psycopg.OperationalError as exc:
            raise _translate(exc) from exc

    async def _apply_change(self, conn: AsyncConnection[Any], change: WeightChange) -> None:
        first = change.steps[0]
        before = await _weight_of(conn, first)
        await apply_steps(conn, change.steps, self._policy)
        after = await _weight_of(conn, first)
        await conn.execute(
            """
            INSERT INTO weight_changes
                (kind, domain, doc_id, version, before, after, evidence, query_ids, note)
            VALUES (%(kind)s, %(domain)s, %(doc_id)s, %(version)s, %(before)s, %(after)s,
                    %(evidence)s, %(query_ids)s, %(note)s)
            """,
            {
                "kind": first.kind,
                "domain": first.domain,
                "doc_id": first.doc_id,
                "version": first.version,
                "before": before,
                "after": after,
                "evidence": change.evidence,
                "query_ids": Jsonb(list(change.query_ids)),
                "note": change.note,
            },
        )
