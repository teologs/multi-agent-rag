"""Escalation tickets: the repository role and its Postgres implementation.

A ticket is the simulated hand-over of a question part to a person. Writes are idempotent:
``(query_id, domain, reason)`` is unique, so a retried request returns the existing ticket
instead of creating a second one.
"""

import logging
from collections.abc import Sequence
from typing import Protocol

import psycopg

from rag_system.db import ConnectionSource
from rag_system.errors import KnowledgeBaseUnavailable
from rag_system.schemas import EscalationItem

logger = logging.getLogger(__name__)


class EscalationRepository(Protocol):
    """Records escalation items and fills in their ticket ids."""

    async def record(self, query_id: str, items: Sequence[EscalationItem]) -> list[EscalationItem]:
        """Store the items (idempotently per query, domain and reason); return them with ids."""
        ...


class PgEscalationRepository:
    """Escalations in Postgres.

    ``DO UPDATE`` (a no-op update) makes ``RETURNING`` yield the id of an existing row too,
    which ``DO NOTHING`` would not.
    """

    def __init__(self, connections: ConnectionSource) -> None:
        self._connections = connections

    async def record(self, query_id: str, items: Sequence[EscalationItem]) -> list[EscalationItem]:
        """Insert all items in one transaction; an existing ticket returns its own id."""
        if not items:
            return []
        recorded: list[EscalationItem] = []
        try:
            async with self._connections.connection() as conn, conn.transaction():
                for item in items:
                    cur = await conn.execute(
                        """
                        INSERT INTO escalations
                            (query_id, domain, reason, sub_query, confidence, suggested_contact)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        ON CONFLICT (query_id, domain, reason)
                        DO UPDATE SET status = escalations.status
                        RETURNING id
                        """,
                        (
                            query_id,
                            item.domain,
                            item.reason,
                            item.sub_query,
                            item.confidence,
                            item.suggested_contact,
                        ),
                    )
                    row = await cur.fetchone()
                    recorded.append(item.model_copy(update={"ticket_id": str(row["id"])}))
        except psycopg.OperationalError as exc:
            raise KnowledgeBaseUnavailable("The ticket store is unavailable.") from exc
        return recorded


class NullEscalationRepository:
    """Records nothing and returns the items without a ticket id.

    For runs that must leave no trace in the database (measurements): the answer then says
    "please contact ..." instead of naming a ticket, which is the same behaviour as when the
    ticket store is down.
    """

    async def record(self, query_id: str, items: Sequence[EscalationItem]) -> list[EscalationItem]:
        """Return ``items`` as they are."""
        return list(items)
