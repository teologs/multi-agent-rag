"""The knowledge base service: the single place where documents are added, changed and removed.

The API, the seed script, the ``kb`` command and the notebook all write through this class, so
every one of them gets the same guarantees:

- **Validated**: a bad document is rejected with field-level errors before any embedding call.
- **Idempotent**: re-submitting identical content changes nothing and costs no embedding tokens.
  The cheap check happens here before embedding; the authoritative one happens inside the
  store's transaction, under the per-document lock.
- **Atomic**: a new version and the retirement of the previous one are one transaction
  (``DocumentStore.replace_document``).
"""

import logging
from typing import Literal
from uuid import UUID

from pydantic import BaseModel

from rag_system.errors import DocumentNotFound
from rag_system.ingestion import (
    DEFAULT_MAX_DOC_BYTES,
    Chunker,
    ParsedDocument,
    chunk_body,
    parse_document,
)
from rag_system.models import ChunkRecord, DocStatus, DocumentRecord, Domain
from rag_system.vector_store import DocumentStore, ReplacePlan, plan_replacement

logger = logging.getLogger(__name__)


class UpsertResult(BaseModel):
    """What an upsert did."""

    doc_id: str
    version: int
    outcome: Literal["created", "new_version", "unchanged"]
    chunks: int
    retired_versions: list[int]


class KnowledgeBaseService:
    """Add, replace, retire, delete and read documents."""

    def __init__(
        self,
        store: DocumentStore,
        *,
        max_doc_bytes: int = DEFAULT_MAX_DOC_BYTES,
        chunker: Chunker = chunk_body,
    ) -> None:
        self._store = store
        self._max_doc_bytes = max_doc_bytes
        self._chunker = chunker

    async def _plan(self, parsed: ParsedDocument, honor_version: bool) -> ReplacePlan:
        versions = await self._store.get_versions(parsed.record.doc_id)
        existing = [(v.version, v.status, v.content_hash) for v in versions]
        explicit = parsed.record.version if parsed.explicit_version and honor_version else None
        return plan_replacement(existing, explicit, parsed.content_hash)

    async def preview(self, text: str, *, source: str, honor_version: bool = True) -> UpsertResult:
        """What ``upsert`` would do, without writing and without any embedding call.

        Raises the same ``InvalidDocument`` / ``DocumentConflict`` errors an upsert would.
        """
        parsed = parse_document(text, source, max_bytes=self._max_doc_bytes, chunker=self._chunker)
        plan = await self._plan(parsed, honor_version)
        return UpsertResult(
            doc_id=parsed.record.doc_id,
            version=plan.version,
            outcome=plan.outcome,
            chunks=0,
            retired_versions=list(plan.retire),
        )

    async def upsert(self, text: str, *, source: str, honor_version: bool = True) -> UpsertResult:
        """Add a document or a new version of it.

        ``source`` is where the text came from (a path or ``"api"``). A ``version:`` in the
        front matter is honoured unless ``honor_version`` is false (the seed script, whose
        files are the source of truth, lets the store number versions). Raises
        ``InvalidDocument``, ``DocumentConflict``, ``EmbeddingUnavailable`` or
        ``KnowledgeBaseUnavailable``; on any of them nothing was written.
        """
        parsed = parse_document(text, source, max_bytes=self._max_doc_bytes, chunker=self._chunker)
        doc_id = parsed.record.doc_id
        plan = await self._plan(parsed, honor_version)
        if plan.outcome == "unchanged":  # the cheap check: no chunking, no embedding call
            return UpsertResult(
                doc_id=doc_id,
                version=plan.version,
                outcome="unchanged",
                chunks=0,
                retired_versions=[],
            )
        result = await self._store.replace_document(
            parsed.record,
            self._chunker(parsed.body),
            content_hash=parsed.content_hash,
            explicit_version=parsed.explicit_version and honor_version,
        )
        return UpsertResult(
            doc_id=doc_id,
            version=result.version,
            outcome=result.outcome,
            chunks=result.chunks,
            retired_versions=result.retired_versions,
        )

    async def retire(self, doc_id: str, version: int | None = None) -> int:
        """Hide a document (one version or all active ones) from search; returns the count.

        Raises ``DocumentNotFound`` when nothing active matched, including a document that is
        already retired.
        """
        changed = await self._store.retire_document(doc_id, version)
        if not changed:
            known = await self._store.get_versions(doc_id)
            raise DocumentNotFound(
                f"{doc_id}: no active version" if known else f"{doc_id}: unknown document"
            )
        return changed

    async def delete(self, doc_id: str, version: int | None = None) -> int:
        """Remove a document (one version or all) and its chunks for good."""
        deleted = await self._store.delete_document(doc_id, version)
        if not deleted:
            raise DocumentNotFound(f"{doc_id}: unknown document or version")
        return deleted

    async def get(self, doc_id: str) -> list[DocumentRecord]:
        """Every version of a document, oldest first. Raises ``DocumentNotFound``."""
        versions = await self._store.get_versions(doc_id)
        if not versions:
            raise DocumentNotFound(f"{doc_id}: unknown document")
        return versions

    async def list(
        self, domain: Domain | None = None, status: DocStatus | None = None
    ) -> list[DocumentRecord]:
        """Document versions, optionally filtered."""
        return await self._store.list_documents(domain, status)

    async def get_chunk(self, chunk_id: UUID) -> ChunkRecord:
        """One chunk with its document's status, also after retirement (old citations resolve)."""
        chunk = await self._store.get_chunk(chunk_id)
        if chunk is None:
            raise DocumentNotFound(f"chunk {chunk_id}: unknown chunk")
        return chunk
