"""``LazyVectorStore``: single open, fail-fast cool-down, and close semantics (offline)."""

import asyncio
from collections.abc import Sequence

import pytest

from rag_system.errors import EmbeddingUnavailable, KnowledgeBaseUnavailable
from rag_system.models import (
    ChunkInput,
    DocStatus,
    DocumentRecord,
    Domain,
    ReplaceResult,
    RetrievedChunk,
)
from rag_system.vector_store import LazyVectorStore, VectorStoreManager


class FakeStore(VectorStoreManager):
    """Records how often it was used and closed."""

    def __init__(self) -> None:
        self.searches = 0
        self.probes = 0
        self.close_calls = 0

    async def add_document(self, doc: DocumentRecord, chunks: Sequence[ChunkInput]) -> None:
        return None

    async def search(self, domain, query, **kwargs) -> list[RetrievedChunk]:
        self.searches += 1
        return []

    async def probe(self, query, domains):
        self.probes += 1
        return {d: None for d in domains}

    async def replace_document(self, doc, chunks, *, content_hash, explicit_version=False):
        return ReplaceResult(outcome="created", version=1)

    async def get_versions(self, doc_id: str) -> list[DocumentRecord]:
        return []

    async def get_chunk(self, chunk_id):
        return None

    async def retire_document(self, doc_id: str, version: int | None = None) -> int:
        return 0

    async def delete_document(self, doc_id: str, version: int | None = None) -> int:
        return 0

    async def list_documents(self, domain=None, status: DocStatus | None = None):
        return []

    async def close(self) -> None:
        self.close_calls += 1


class Clock:
    """A clock the test moves by hand."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Opener:
    """A factory that counts its calls, can be slowed down and can fail on demand."""

    def __init__(self) -> None:
        self.calls = 0
        self.store = FakeStore()
        self.failure: Exception | None = None
        self.gate: asyncio.Event | None = None

    async def __call__(self) -> VectorStoreManager:
        self.calls += 1
        if self.gate is not None:
            await self.gate.wait()
        else:
            await asyncio.sleep(0)
        if self.failure is not None:
            raise self.failure
        return self.store


async def search(store: VectorStoreManager) -> list[RetrievedChunk]:
    return await store.search(Domain.TECHNICAL, "anything")


async def test_ten_concurrent_first_callers_open_the_store_once():
    opener = Opener()
    lazy = LazyVectorStore(opener)
    await asyncio.gather(*(search(lazy) for _ in range(10)))
    assert opener.calls == 1
    assert opener.store.searches == 10


async def test_a_failed_open_fails_fast_during_the_cool_down_and_is_retried_after_it():
    clock = Clock()
    opener = Opener()
    opener.failure = ConnectionError("db down")
    lazy = LazyVectorStore(opener, retry_after_s=5, clock=clock)

    with pytest.raises(KnowledgeBaseUnavailable) as first:
        await search(lazy)
    assert isinstance(first.value.__cause__, ConnectionError)
    assert opener.calls == 1

    clock.now += 4.9  # still inside the window: no new attempt
    with pytest.raises(KnowledgeBaseUnavailable):
        await search(lazy)
    assert opener.calls == 1

    clock.now += 0.2  # window over, database back
    opener.failure = None
    await search(lazy)
    assert opener.calls == 2
    await search(lazy)
    assert opener.calls == 2, "once open, the store is kept"


async def test_concurrent_callers_during_an_outage_cause_one_attempt():
    opener = Opener()
    opener.failure = ConnectionError("db down")
    lazy = LazyVectorStore(opener, clock=Clock())
    results = await asyncio.gather(*(search(lazy) for _ in range(10)), return_exceptions=True)
    assert all(isinstance(r, KnowledgeBaseUnavailable) for r in results)
    assert opener.calls == 1


async def test_a_still_failing_store_restarts_the_cool_down():
    clock = Clock()
    opener = Opener()
    opener.failure = ConnectionError("db down")
    lazy = LazyVectorStore(opener, retry_after_s=5, clock=clock)
    for _ in range(2):
        with pytest.raises(KnowledgeBaseUnavailable):
            await search(lazy)
        clock.now += 5.1
    assert opener.calls == 2


async def test_domain_errors_from_the_factory_keep_their_type():
    opener = Opener()
    opener.failure = EmbeddingUnavailable("no embeddings")
    with pytest.raises(EmbeddingUnavailable):
        await search(LazyVectorStore(opener))


async def test_cancelling_an_open_is_not_remembered_as_a_failure():
    opener = Opener()
    opener.gate = asyncio.Event()  # the open hangs until released
    lazy = LazyVectorStore(opener, clock=Clock())
    task = asyncio.create_task(search(lazy))
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    opener.gate.set()
    await search(lazy)  # not blocked by a cool-down
    assert opener.calls == 2


async def test_close_waits_for_an_open_in_progress_and_then_closes_the_store():
    opener = Opener()
    opener.gate = asyncio.Event()
    lazy = LazyVectorStore(opener)
    opening = asyncio.create_task(search(lazy))
    await asyncio.sleep(0.01)
    closing = asyncio.create_task(lazy.close())
    await asyncio.sleep(0.01)
    assert not closing.done(), "close must wait for the open"

    opener.gate.set()
    await asyncio.gather(opening, closing)
    assert opener.store.close_calls == 1


async def test_close_twice_is_a_no_op_and_a_closed_store_refuses_calls():
    opener = Opener()
    lazy = LazyVectorStore(opener)
    await search(lazy)
    await lazy.close()
    await lazy.close()
    assert opener.store.close_calls == 1
    with pytest.raises(KnowledgeBaseUnavailable, match="closed"):
        await search(lazy)


async def test_closing_a_store_that_was_never_opened_does_not_open_it():
    opener = Opener()
    lazy = LazyVectorStore(opener)
    await lazy.close()
    assert opener.calls == 0


async def test_a_probe_goes_through_the_lazy_store_to_the_opened_one_without_searches():
    opener = Opener()
    lazy = LazyVectorStore(opener)
    found = await lazy.probe("anything", [Domain.TECHNICAL])
    assert found == {Domain.TECHNICAL: None}
    assert (opener.store.probes, opener.store.searches) == (1, 0)  # the inner store's own probe
