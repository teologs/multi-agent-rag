"""Query logging: build the entry from a finished request and record it, best effort.

Logging must never change a response: a slow or broken log database is logged and ignored
(``log_timeout_s``). The query text is truncated, and only the listed fields of each domain are
kept, so a huge ``debug`` payload never reaches the database. The numbered sources of the
answer are kept too (marker, chunk, document, domain): they are how feedback on a source
finds its way back to a document and a domain.
"""

import asyncio
import logging
from collections.abc import Sequence

from rag_system.log_store import QueryLogWriter
from rag_system.records import ConflictStatusText, DomainLog, LoggedCitation, QueryLogEntry
from rag_system.schemas import DomainAnswer, QueryResponse
from rag_system.usage import UsageSummary
from rag_system.utils import log_contained_failure

logger = logging.getLogger(__name__)

HTTP_OK = 200
HTTP_UNAVAILABLE = 503


def entry_from_response(  # noqa: PLR0913 - the response and the facts only the orchestrator knows
    query: str,
    response: QueryResponse,
    answers: Sequence[DomainAnswer],
    usage: UsageSummary,
    *,
    complexity: str | None,
    conflict_status: ConflictStatusText | None,
    preset: str | None = None,
) -> QueryLogEntry:
    """The log entry of a finished request (200, or 503 when every needed domain failed)."""
    errors = {a.domain: a.error for a in answers if a.error}
    degraded = {a.domain: a.trace.degraded for a in answers if a.trace.degraded}
    confidence = response.confidence.per_domain
    return QueryLogEntry(
        query_id=response.query_id,
        query=query,
        in_scope=response.in_scope,
        classification_fallback=response.classification_fallback,
        complexity=complexity,
        domains={
            d.domain: DomainLog(
                status=d.status,
                latency_ms=d.latency_ms,
                confidence=confidence[d.domain].score if d.domain in confidence else None,
                citations_used=d.citations_used,
                error=errors.get(d.domain),
                degraded=degraded.get(d.domain, []),
                secondary=d.secondary,
            )
            for d in response.domains
        },
        citations=[
            LoggedCitation(
                marker=c.marker,
                chunk_id=c.chunk_id,
                doc_id=c.doc_id,
                version=c.version,
                domain=c.domain,
            )
            for c in response.citations
        ],
        confidence_level=response.confidence.level,
        conflict_status=conflict_status,
        total_ms=response.total_ms,
        models=usage.models,
        fallback_calls=usage.fallback_calls,
        tokens=usage.tokens,
        preset=preset,
        http_status=HTTP_UNAVAILABLE if response.all_agents_failed() else HTTP_OK,
    )


class QueryLogger:
    """Records entries without ever raising and without waiting longer than ``timeout_s``."""

    def __init__(
        self, repository: QueryLogWriter, *, timeout_s: float = 2.0, max_query_chars: int = 2000
    ) -> None:
        self._repository = repository
        self._timeout_s = timeout_s
        self._max_chars = max_query_chars

    async def log(self, entry: QueryLogEntry) -> None:
        """Record ``entry``; a failure or timeout is logged and ignored."""
        entry = entry.model_copy(update={"query": entry.query[: self._max_chars]})
        try:
            async with asyncio.timeout(self._timeout_s):
                await self._repository.record(entry)
        except TimeoutError:
            logger.warning(
                "Recording the query log entry took longer than %gs; the response is unaffected",
                self._timeout_s,
            )
        except Exception:  # containment boundary: logging is optional
            log_contained_failure(
                logger, "Recording the query log entry failed; the response is unaffected"
            )

    async def log_failure(
        self, query_id: str, query: str, http_status: int, total_ms: int = 0
    ) -> None:
        """Record a request that produced no response (a timeout), with what is known."""
        await self.log(
            QueryLogEntry(
                query_id=query_id, query=query, http_status=http_status, total_ms=total_ms
            )
        )
