"""Test doubles: deterministic embeddings and an in-memory vector store."""

import asyncio
import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, override
from uuid import UUID

from langchain_core.embeddings import Embeddings
from langchain_core.runnables import Runnable, RunnableConfig

from rag_system.assessment import Assessor, ResolutionSettings, WeightProvider
from rag_system.confidence import ConfidenceThresholds
from rag_system.conflicts import ConflictDetector, DetectedConflicts
from rag_system.domains import DOMAINS
from rag_system.errors import DocumentConflict
from rag_system.escalation import Escalator
from rag_system.escalation_store import EscalationRepository
from rag_system.learning import DEFAULT_POLICY, LearningPolicy, ema_step, ema_undo
from rag_system.models import (
    Authority,
    ChunkInput,
    ChunkRecord,
    DocStatus,
    DocumentRecord,
    Domain,
    ProbeHit,
    ReplaceResult,
    RetrievedChunk,
    SearchMode,
    chunk_uuid,
)
from rag_system.records import (
    NEUTRAL_WEIGHT,
    CreditStep,
    DocumentKey,
    FeedbackOutcome,
    FeedbackRecord,
    NegativeFeedback,
    QueryLogEntry,
    WeightChange,
)
from rag_system.routing_guard import DEFAULT_ROUTING_POLICY, RoutingPolicy
from rag_system.schemas import ConfidenceSignals, EscalationItem
from rag_system.vector_store import (
    VectorStoreManager,
    check_search_args,
    plan_replacement,
    rrf_fuse,
)

_WORD = re.compile(r"[a-z0-9]+")


class HashingEmbeddings(Embeddings):
    """Bag-of-words vectors: each word is hashed into one of ``dimensions`` buckets.

    Free, offline and deterministic. Texts that share words get similar vectors, so tests
    can check retrieval plumbing. It is NOT a semantic model: paraphrases do not match.
    """

    def __init__(self, dimensions: int = 1536):
        self.dimensions = dimensions

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dimensions
        for word in _WORD.findall(text.lower()):
            bucket = (
                int(hashlib.md5(word.encode(), usedforsecurity=False).hexdigest(), 16)
                % self.dimensions
            )
            vec[bucket] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        if norm == 1.0 and not any(vec):
            vec[0] = 1.0  # an all-zero vector has no direction (cosine distance is undefined)
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class CannedRetriever:
    """A ``Retriever`` that returns fixed chunks per domain and records every call.

    What agent tests use: they care about what the agent does with the chunks, not about how
    they were found.
    """

    def __init__(self, chunks_by_domain: dict[Domain, list[RetrievedChunk]] | None = None) -> None:
        self.chunks_by_domain = chunks_by_domain or {}
        self.search_calls: list[dict[str, Any]] = []

    async def search(  # noqa: PLR0913 - mirrors the retriever interface
        self,
        domain: Domain,
        query: str,
        *,
        k: int = 4,
        fetch_k: int | None = None,
        mode: SearchMode = SearchMode.HYBRID,
        filters: Mapping[str, str] | None = None,
    ) -> list[RetrievedChunk]:
        self.search_calls.append(
            {"domain": domain, "query": query, "k": k, "fetch_k": fetch_k, "mode": mode}
        )
        return self.chunks_by_domain.get(domain, [])[:k]


class CannedProbe:
    """A ``DomainProbe`` that answers with fixed hits per domain and records every call.

    ``fail=True`` makes it raise, to check that the routing guard contains a broken probe.
    """

    def __init__(self, hits: Mapping[Domain, ProbeHit | None] | None = None, *, fail: bool = False):
        self.hits = dict(hits or {})
        self.fail = fail
        self.calls: list[tuple[str, list[Domain]]] = []

    async def probe(self, query: str, domains: Sequence[Domain]) -> dict[Domain, ProbeHit | None]:
        self.calls.append((query, list(domains)))
        if self.fail:
            raise RuntimeError("probe down")
        return {d: self.hits.get(d) for d in domains}


def _tokens(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


@dataclass
class _StoredChunk:
    doc: DocumentRecord
    chunk: ChunkInput
    vector: list[float]

    @property
    def chunk_id(self) -> UUID:
        return chunk_uuid(self.doc.doc_id, self.doc.version, self.chunk.chunk_index)


class InMemoryVectorStore(VectorStoreManager):
    """A real, small ``VectorStoreManager`` that needs no database.

    The dense leg ranks by cosine similarity of ``HashingEmbeddings`` vectors, the keyword leg
    by the number of query words a chunk contains, and ``rrf_fuse`` merges them, exactly as
    the Postgres implementation does. Re-adding a document version replaces its chunks (ids are
    deterministic), retired documents are never returned, and ties break on the chunk id.
    """

    def __init__(self, embeddings: Embeddings | None = None) -> None:
        self._embeddings = embeddings or HashingEmbeddings()
        self._documents: dict[tuple[str, int], DocumentRecord] = {}
        self._chunks: dict[tuple[str, int], list[_StoredChunk]] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    async def _embed(self, doc: DocumentRecord, chunks: Sequence[ChunkInput]) -> list[list[float]]:
        texts = [f"{doc.title}\n{c.content}" for c in chunks]
        return await self._embeddings.aembed_documents(texts) if texts else []

    @override
    async def add_document(self, doc: DocumentRecord, chunks: Sequence[ChunkInput]) -> None:
        vectors = await self._embed(doc, chunks)
        key = (doc.doc_id, doc.version)
        if doc.status == DocStatus.ACTIVE and any(
            d.doc_id == doc.doc_id and d.version != doc.version and d.status == DocStatus.ACTIVE
            for d in self._documents.values()
        ):
            raise DocumentConflict(f"{doc.doc_id} already has another active version")
        stored = doc.model_copy()  # one record shared by the document and its chunks
        self._documents[key] = stored
        self._chunks[key] = [
            _StoredChunk(stored, c, v) for c, v in zip(chunks, vectors, strict=True)
        ]

    @override
    async def search(
        self,
        domain: Domain,
        query: str,
        *,
        k: int = 4,
        fetch_k: int | None = None,
        mode: SearchMode = SearchMode.HYBRID,
        filters: Mapping[str, str] | None = None,
    ) -> list[RetrievedChunk]:
        fetch_k = check_search_args(query, k, fetch_k, filters)
        candidates = [
            c
            for chunks in self._chunks.values()
            for c in chunks
            if c.doc.domain == domain
            and c.doc.status == DocStatus.ACTIVE
            and all(str(getattr(c.doc, name)) == value for name, value in (filters or {}).items())
        ]
        query_vector = (
            await self._embeddings.aembed_query(query) if mode != SearchMode.KEYWORD else None
        )
        similarity = {
            c.chunk_id: sum(a * b for a, b in zip(query_vector, c.vector, strict=True))
            for c in candidates
            if query_vector is not None
        }
        query_words = _tokens(query)
        overlap = {
            c.chunk_id: len(
                query_words & _tokens(f"{c.doc.doc_id} {c.doc.title} {c.chunk.content}")
            )
            for c in candidates
        }

        def ranked(scores: dict[UUID, float]) -> list[UUID]:
            return sorted(scores, key=lambda cid: (-scores[cid], str(cid)))[:fetch_k]

        dense = ranked(similarity)
        keyword = ranked({cid: n for cid, n in overlap.items() if n > 0})
        if mode == SearchMode.DENSE:
            scores = {cid: similarity[cid] for cid in dense}
        elif mode == SearchMode.KEYWORD:
            scores = {cid: float(overlap[cid]) for cid in keyword}
        else:
            scores = rrf_fuse([dense, keyword])
        top = sorted(scores, key=lambda cid: (-scores[cid], str(cid)))[:k]
        by_id = {c.chunk_id: c for c in candidates}
        return [
            RetrievedChunk(
                chunk_id=cid,
                doc_id=by_id[cid].doc.doc_id,
                version=by_id[cid].doc.version,
                title=by_id[cid].doc.title,
                section=by_id[cid].chunk.section,
                content=by_id[cid].chunk.content,
                authority=by_id[cid].doc.authority,
                effective_date=by_id[cid].doc.effective_date,
                score=scores[cid],
                similarity=similarity.get(cid),
                dense_rank=dense.index(cid) + 1 if cid in dense else None,
                keyword_rank=keyword.index(cid) + 1 if cid in keyword else None,
            )
            for cid in top
        ]

    @override
    async def replace_document(
        self,
        doc: DocumentRecord,
        chunks: Sequence[ChunkInput],
        *,
        content_hash: str,
        explicit_version: bool = False,
    ) -> ReplaceResult:
        vectors = await self._embed(doc, chunks)
        async with self._locks.setdefault(doc.doc_id, asyncio.Lock()):
            existing = [
                (version, stored.status, stored.content_hash)
                for (stored_id, version), stored in self._documents.items()
                if stored_id == doc.doc_id
            ]
            plan = plan_replacement(
                existing, doc.version if explicit_version else None, content_hash
            )
            if plan.outcome == "unchanged":
                return ReplaceResult(outcome="unchanged", version=plan.version)
            for version in plan.retire:
                self._documents[(doc.doc_id, version)].status = DocStatus.RETIRED
            stored = doc.model_copy(
                update={
                    "version": plan.version,
                    "status": DocStatus.ACTIVE,
                    "content_hash": content_hash,
                }
            )
            key = (doc.doc_id, plan.version)
            self._documents[key] = stored
            self._chunks[key] = [
                _StoredChunk(stored, c, v) for c, v in zip(chunks, vectors, strict=True)
            ]
        return ReplaceResult(
            outcome=plan.outcome,
            version=plan.version,
            retired_versions=list(plan.retire),
            chunks=len(chunks),
        )

    @override
    async def get_versions(self, doc_id: str) -> list[DocumentRecord]:
        return [
            d.model_copy()
            for (stored_id, _), d in sorted(self._documents.items())
            if stored_id == doc_id
        ]

    @override
    async def get_chunk(self, chunk_id: UUID) -> ChunkRecord | None:
        for stored_chunks in self._chunks.values():
            for stored in stored_chunks:
                if stored.chunk_id == chunk_id:
                    doc = stored.doc
                    return ChunkRecord(
                        chunk_id=chunk_id,
                        doc_id=doc.doc_id,
                        version=doc.version,
                        domain=doc.domain,
                        title=doc.title,
                        section=stored.chunk.section,
                        content=stored.chunk.content,
                        document_status=doc.status,
                    )
        return None

    @override
    async def retire_document(self, doc_id: str, version: int | None = None) -> int:
        changed = 0
        for (stored_id, stored_version), doc in self._documents.items():
            matches = stored_id == doc_id and version in (None, stored_version)
            if matches and doc.status == DocStatus.ACTIVE:
                doc.status = DocStatus.RETIRED
                changed += 1
        return changed

    @override
    async def delete_document(self, doc_id: str, version: int | None = None) -> int:
        keys = [k for k in self._documents if k[0] == doc_id and version in (None, k[1])]
        for key in keys:
            del self._documents[key]
            del self._chunks[key]
        return len(keys)

    @override
    async def list_documents(
        self, domain: Domain | None = None, status: DocStatus | None = None
    ) -> list[DocumentRecord]:
        return [
            doc.model_copy()
            for _, doc in sorted(self._documents.items())
            if domain in (None, doc.domain) and status in (None, doc.status)
        ]

    @override
    async def close(self) -> None:
        return None


class InMemoryEscalationRepository:
    """An ``EscalationRepository`` in a dict: the same idempotency rule as the Postgres table."""

    def __init__(self) -> None:
        self.rows: dict[tuple[str, str, str], str] = {}
        self.calls = 0

    async def record(self, query_id: str, items: Sequence[EscalationItem]) -> list[EscalationItem]:
        self.calls += 1
        out = []
        for item in items:
            key = (query_id, item.domain, item.reason)
            ticket = self.rows.setdefault(key, f"ticket-{len(self.rows) + 1}")
            out.append(item.model_copy(update={"ticket_id": ticket}))
        return out


class FailingEscalationRepository:
    """A repository that raises (or hangs) to prove that recording is best effort."""

    def __init__(self, error: Exception | None = None, delay: float = 0) -> None:
        self.error = error or RuntimeError("database down")
        self.delay = delay

    async def record(self, query_id: str, items: Sequence[EscalationItem]) -> list[EscalationItem]:
        if self.delay:
            await asyncio.sleep(self.delay)
        raise self.error


# Evidence that scores high under ``TEST_THRESHOLDS``: tests that are not about confidence use it.
STRONG_SIGNALS = ConfidenceSignals(
    top_dense_similarity=0.8, retrieved=2, relevant=2, citation_coverage=1.0, attempts=1
)


class InMemoryQueryLog:
    """A ``QueryLogRepository`` in a dict."""

    def __init__(self) -> None:
        self.entries: dict[str, QueryLogEntry] = {}
        self.calls = 0

    async def record(self, entry: QueryLogEntry) -> None:
        self.calls += 1
        self.entries[entry.query_id] = entry.model_copy()

    async def get(self, query_id: str) -> QueryLogEntry | None:
        return self.entries.get(query_id)

    async def prune(self, older_than: timedelta) -> int:
        cutoff = datetime.now(UTC) - older_than
        old = [k for k, e in self.entries.items() if e.created_at and e.created_at < cutoff]
        for key in old:
            del self.entries[key]
        return len(old)


class FailingQueryLog:
    """A query log that raises or hangs, to prove that logging is best effort."""

    def __init__(self, delay: float = 0) -> None:
        self.delay = delay

    async def record(self, entry: QueryLogEntry) -> None:
        if self.delay:
            await asyncio.sleep(self.delay)
        raise RuntimeError("log database down")


class InMemoryLearning:
    """Feedback and weights in dicts: the Postgres semantics."""

    def __init__(
        self,
        domains: Sequence[str] = ("technical", "business", "compliance"),
        policy: LearningPolicy = DEFAULT_POLICY,
    ) -> None:
        self.policy = policy
        self.weight = dict.fromkeys(domains, 1.0)
        self.updates = dict.fromkeys(domains, 0)
        self.document_weight: dict[DocumentKey, float] = {}
        self.feedback: dict[str, FeedbackRecord] = {}

    async def get_all(self) -> dict[str, float]:  # WeightRepository
        return dict(self.weight)

    async def get_documents(self) -> dict[DocumentKey, float]:
        return dict(self.document_weight)

    async def apply(self, steps: Sequence[CreditStep]) -> dict[str, float]:
        self.apply_steps(steps, undo=False)
        return dict(self.weight)

    def apply_steps(self, steps: Sequence[CreditStep], *, undo: bool) -> None:
        for step in steps:
            move = ema_undo if undo else ema_step
            if step.kind == "document":
                key = DocumentKey(str(step.doc_id), int(step.version or 0))
                current = self.document_weight.get(key, NEUTRAL_WEIGHT)
                self.document_weight[key] = move(current, step.target, step.rate, self.policy)
                continue
            domain = str(step.domain)
            current = self.weight.setdefault(domain, 1.0)
            self.weight[domain] = move(current, step.target, step.rate, self.policy)
            delta = -1 if undo else 1
            self.updates[domain] = max(self.updates.get(domain, 0) + delta, 0)

    async def record(self, feedback: FeedbackRecord) -> FeedbackOutcome:
        previous = self.feedback.get(feedback.query_id)
        if previous is not None:
            self.apply_steps(previous.credit.steps, undo=True)
        self.feedback[feedback.query_id] = feedback
        self.apply_steps(feedback.credit.steps, undo=False)
        return "updated" if previous is not None else "created"


class InMemoryReview:
    """A ``ReviewRepository`` over an ``InMemoryLearning``: the Postgres semantics."""

    def __init__(self, learning: InMemoryLearning) -> None:
        self.learning = learning
        self.reviewed: dict[str, FeedbackRecord] = {}  # the version of the feedback that was read
        self.changes: list[tuple[WeightChange, float, float]] = []  # change, before, after

    async def negative_feedback(self, since: datetime | None = None) -> list[NegativeFeedback]:
        return [
            NegativeFeedback(query_id=q, comment=f.comment, flags=tuple(f.flags))
            for q, f in sorted(self.learning.feedback.items())
            if f.rating == "down" and self.reviewed.get(q) is not f  # corrected: unreviewed again
        ]

    async def apply(self, changes: Sequence[WeightChange], reviewed: Sequence[str]) -> None:
        for change in changes:
            first = change.steps[0]
            if first.kind == "document":
                key = DocumentKey(str(first.doc_id), int(first.version or 0))
                before = self.learning.document_weight.get(key, NEUTRAL_WEIGHT)
            else:
                before = self.learning.weight.get(str(first.domain), NEUTRAL_WEIGHT)
            self.learning.apply_steps(change.steps, undo=False)
            if first.kind == "document":
                after = self.learning.document_weight[key]
            else:
                after = self.learning.weight[str(first.domain)]
            self.changes.append((change, before, after))
        for query_id in reviewed:
            self.reviewed[query_id] = self.learning.feedback[query_id]


class FailingWeights:
    """A weight source that fails, then recovers, to test the cached provider."""

    def __init__(
        self, weights: dict[str, float], documents: dict[DocumentKey, float] | None = None
    ) -> None:
        self.weights_now = weights
        self.documents_now = documents or {}
        self.fail = False
        self.reads = 0

    async def get_all(self) -> dict[str, float]:
        self.reads += 1
        if self.fail:
            raise RuntimeError("weights table unreachable")
        return dict(self.weights_now)

    async def get_documents(self) -> dict[DocumentKey, float]:
        if self.fail:
            raise RuntimeError("weights table unreachable")
        return dict(self.documents_now)


TEST_THRESHOLDS = ConfidenceThresholds(high=0.7, low=0.4, sim_low=0.2, sim_high=0.6)


class NoConflicts(Runnable[Any, Any]):
    """A conflict-detector model that always reports no conflicts, and counts its calls."""

    def __init__(self) -> None:
        self.calls: list[Any] = []

    def invoke(self, input: Any, config: RunnableConfig | None = None, **kwargs: Any) -> Any:
        self.calls.append(input)
        return DetectedConflicts(conflicts=[])


def make_assessor(
    detector_llm: Runnable[Any, Any] | None = None,
    repository: EscalationRepository | None = None,
    weights: WeightProvider | None = None,
    routing: RoutingPolicy | None = None,
) -> Assessor:
    """A real ``Assessor`` on fakes: no conflicts found, tickets kept in memory, weights 1.0."""
    return Assessor(
        ConflictDetector(detector_llm or NoConflicts()),
        Escalator(repository or InMemoryEscalationRepository(), DOMAINS),
        ResolutionSettings(
            {"official": 1.0, "wiki": 0.5},
            0.15,
            TEST_THRESHOLDS,
            {c.name: c.precedence for c in DOMAINS.values()},
        ),
        weights,
        routing or DEFAULT_ROUTING_POLICY,
    )


def make_chunk(  # noqa: PLR0913 - a test factory with one keyword per field
    doc_id: str,
    content: str,
    *,
    version: int = 1,
    index: int = 0,
    section: str = "Section",
    score: float = 0.03,
    similarity: float | None = 0.8,
    authority: Authority = Authority.OFFICIAL,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_uuid(doc_id, version, index),
        doc_id=doc_id,
        version=version,
        title=f"Title of {doc_id}",
        section=section,
        content=content,
        authority=authority,
        score=score,
        similarity=similarity,
    )
