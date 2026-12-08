"""Load the documents under ``data/`` through the knowledge base service.

The files are the source of truth: a changed file becomes a new version (the store numbers the
versions, so the ``version:`` in the front matter is not used), an unchanged file costs nothing,
and ``prune`` retires documents that were loaded from a file that no longer exists. Documents
that came from somewhere else (the API) have no file under ``root`` and are never pruned.
"""

import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path

from rag_system.errors import InvalidDocument, RagError
from rag_system.ingestion import parse_document
from rag_system.knowledge_base import KnowledgeBaseService, UpsertResult
from rag_system.models import DocStatus, Domain

logger = logging.getLogger(__name__)

MAX_SEED_BYTES = 10_000_000  # the service enforces the real limit; parsing here only needs ids


@dataclass
class SeedReport:
    """What a seed run did (or, with ``dry_run``, would do)."""

    results: dict[str, UpsertResult] = field(default_factory=dict)  # by file path
    failures: dict[str, str] = field(default_factory=dict)  # file path -> problems
    pruned: list[str] = field(default_factory=list)  # doc ids retired (or that would be)
    dry_run: bool = False

    def count(self, outcome: str) -> int:
        """How many files ended with ``outcome``."""
        return sum(1 for r in self.results.values() if r.outcome == outcome)

    @property
    def ok(self) -> bool:
        """True when every file was processed."""
        return not self.failures


async def seed_directory(  # noqa: PLR0913 - the service, the folder and the three switches
    service: KnowledgeBaseService,
    root: Path,
    *,
    domain: Domain | None = None,
    dry_run: bool = False,
    prune: bool = False,
    concurrency: int = 4,
) -> SeedReport:
    """Add or update every ``*.md`` under ``root``; optionally only one domain's files.

    Files are processed concurrently (each may wait on the embedding API), ``concurrency`` at a
    time. A file that is invalid is reported and skipped; a provider or database outage stops
    the run (the error propagates, and what was already stored stays consistent per document).
    """
    paths = await asyncio.to_thread(lambda: sorted(root.rglob("*.md")))
    report = SeedReport(dry_run=dry_run)
    seen: set[str] = set()
    limit = asyncio.Semaphore(concurrency)

    async def one(path: Path) -> None:
        text = await asyncio.to_thread(path.read_text, encoding="utf-8")
        try:
            parsed = parse_document(text, path.as_posix(), max_bytes=MAX_SEED_BYTES)
        except InvalidDocument as exc:
            report.failures[path.as_posix()] = _describe(exc)
            return
        if domain is not None and parsed.record.domain != domain:
            return
        seen.add(parsed.record.doc_id)
        async with limit:
            try:
                call = service.preview if dry_run else service.upsert
                report.results[path.as_posix()] = await call(
                    text, source=path.as_posix(), honor_version=False
                )
            except RagError as exc:
                if not isinstance(exc, InvalidDocument) and exc.http_status >= 500:  # noqa: PLR2004
                    raise
                report.failures[path.as_posix()] = _describe(exc)

    async with asyncio.TaskGroup() as group:
        for path in paths:
            group.create_task(one(path))
    if prune:
        report.pruned = await _prune(service, root, seen, domain, dry_run)
    return report


def _describe(exc: RagError) -> str:
    errors = getattr(exc, "errors", None)
    if errors:
        return "; ".join(f"{e['field']}: {e['message']}" for e in errors)
    return str(exc)


async def _prune(
    service: KnowledgeBaseService,
    root: Path,
    seen: set[str],
    domain: Domain | None,
    dry_run: bool,
) -> list[str]:
    """Retire active documents loaded from a file under ``root`` that is gone."""
    base = root.as_posix().rstrip("/") + "/"
    candidates = {
        d.doc_id: d.source_path
        for d in await service.list(domain, DocStatus.ACTIVE)
        if d.source_path and d.source_path.startswith(base) and d.doc_id not in seen
    }
    gone = sorted(
        await asyncio.to_thread(
            lambda: [doc_id for doc_id, path in candidates.items() if not Path(path).exists()]
        )
    )
    if not dry_run:
        for doc_id in gone:
            await service.retire(doc_id)
            logger.info("Retired %s: its file was removed", doc_id)
    return gone
