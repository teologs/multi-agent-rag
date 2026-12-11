"""One behavioural contract that every ``VectorStoreManager`` implementation must satisfy.

The cases check membership and order, never score values, so they hold for any ranking
function.
"""

import asyncio
from uuid import uuid4

import pytest

from rag_system.errors import DocumentConflict
from rag_system.models import (
    Authority,
    ChunkInput,
    DocStatus,
    DocumentRecord,
    Domain,
    SearchMode,
)
from rag_system.vector_store import MAX_K, PgVectorStoreManager, VectorStoreManager

T, C = Domain.TECHNICAL, Domain.COMPLIANCE


def doc(doc_id: str, *, domain: Domain = T, version: int = 1, **kw) -> DocumentRecord:
    return DocumentRecord(
        doc_id=doc_id, version=version, domain=domain, title=f"Title {doc_id}", **kw
    )


def chunks(*texts: str) -> list[ChunkInput]:
    return [ChunkInput(chunk_index=i, section=f"S{i}", content=t) for i, t in enumerate(texts)]


ROLLBACK = "rollctl rollback restores the previous canary release of a service"
TIMEOUT = "ERR5021 means the gateway timed out waiting for a downstream service"


async def doc_ids(store: VectorStoreManager, query: str, domain: Domain = T, **kw) -> list[str]:
    return [h.doc_id for h in await store.search(domain, query, **kw)]


async def test_added_document_is_found_in_the_top_k(store):
    await store.add_document(doc("A"), chunks(ROLLBACK))
    await store.add_document(doc("B"), chunks(TIMEOUT))
    assert (await doc_ids(store, "rollctl rollback canary", k=1))[0] == "A"


@pytest.mark.parametrize("mode", list(SearchMode))
async def test_every_search_mode_finds_a_matching_chunk(store, mode):
    await store.add_document(doc("A"), chunks(ROLLBACK))
    assert "A" in await doc_ids(store, "rollctl rollback canary", mode=mode)


async def test_re_adding_the_same_version_does_not_duplicate_chunks(store):
    await store.add_document(doc("A"), chunks(ROLLBACK, TIMEOUT))
    await store.add_document(doc("A"), chunks(ROLLBACK, TIMEOUT))
    hits = await store.search(T, "rollctl gateway service", k=MAX_K)
    assert len({h.chunk_id for h in hits}) == len(hits) == 2


async def test_re_adding_with_fewer_chunks_removes_the_extra_ones(store):
    await store.add_document(doc("A"), chunks(ROLLBACK, TIMEOUT))
    await store.add_document(doc("A"), chunks(ROLLBACK))
    hits = await store.search(T, "rollctl gateway service timed", k=MAX_K)
    assert [h.content for h in hits] == [ROLLBACK]


async def test_a_retired_version_is_never_returned(store):
    await store.add_document(doc("A"), chunks(ROLLBACK))
    assert await store.retire_document("A") == 1
    assert await doc_ids(store, "rollctl rollback canary") == []


async def test_retiring_one_version_leaves_other_versions_searchable(store):
    await store.add_document(doc("A", version=1, status=DocStatus.RETIRED), chunks(ROLLBACK))
    await store.add_document(doc("A", version=2), chunks(ROLLBACK))
    versions = {h.version for h in await store.search(T, "rollctl rollback canary", k=MAX_K)}
    assert versions == {2}


@pytest.mark.parametrize("doc_id", ["UNKNOWN", "A"])
async def test_retire_returns_zero_for_an_unknown_or_already_retired_document(store, doc_id):
    await store.add_document(doc("A"), chunks(ROLLBACK))
    await store.retire_document("A")
    assert await store.retire_document(doc_id) == 0


async def test_a_hard_delete_removes_the_chunks(store):
    await store.add_document(doc("A"), chunks(ROLLBACK))
    await store.add_document(doc("B"), chunks(TIMEOUT))
    assert await store.delete_document("A") == 1
    assert "A" not in await doc_ids(store, "rollctl rollback canary", k=MAX_K)
    assert [d.doc_id for d in await store.list_documents()] == ["B"]
    assert await store.delete_document("A") == 0


async def test_k_limits_the_results(store):
    await store.add_document(doc("A"), chunks(*[f"{ROLLBACK} part {i}" for i in range(6)]))
    assert len(await store.search(T, "rollctl rollback", k=3)) == 3
    assert len(await store.search(T, "rollctl rollback", k=MAX_K)) == 6


async def test_results_are_ordered_by_score_with_a_deterministic_tie_break(store):
    await store.add_document(doc("A"), chunks(*["identical text about rollback"] * 4))
    first = await store.search(T, "identical rollback", k=4)
    again = await store.search(T, "identical rollback", k=4)
    assert [h.chunk_id for h in first] == [h.chunk_id for h in again]
    keys = [(-h.score, str(h.chunk_id)) for h in first]
    assert keys == sorted(keys)


@pytest.mark.parametrize("query", ["", "   "])
async def test_an_empty_query_raises_value_error(store, query):
    with pytest.raises(ValueError, match="query"):
        await store.search(T, query)


@pytest.mark.parametrize("k", [0, MAX_K + 1])
async def test_k_out_of_range_raises_value_error(store, k):
    with pytest.raises(ValueError, match="k must be"):
        await store.search(T, "rollback", k=k)


async def test_an_unknown_filter_raises_value_error(store):
    with pytest.raises(ValueError, match="Unsupported filters"):
        await store.search(T, "rollback", filters={"content": "x"})


async def test_the_doc_id_filter_restricts_results(store):
    await store.add_document(doc("A"), chunks(ROLLBACK))
    await store.add_document(doc("B"), chunks(ROLLBACK))
    assert set(await doc_ids(store, "rollctl rollback", k=MAX_K, filters={"doc_id": "B"})) == {"B"}


async def test_the_authority_filter_restricts_results(store):
    await store.add_document(doc("A"), chunks(ROLLBACK))
    await store.add_document(doc("W", authority=Authority.WIKI), chunks(ROLLBACK))
    hits = await doc_ids(store, "rollctl rollback", k=MAX_K, filters={"authority": "wiki"})
    assert set(hits) == {"W"}


async def test_domains_are_isolated(store):
    await store.add_document(doc("A"), chunks(ROLLBACK))
    await store.add_document(doc("P", domain=C), chunks("retention policy for audit logs"))
    assert "A" not in await doc_ids(store, "rollctl rollback canary", domain=C, k=MAX_K)
    assert "P" not in await doc_ids(store, "retention policy audit", domain=T, k=MAX_K)


async def test_list_documents_filters_by_domain_and_status(store):
    await store.add_document(doc("A"), chunks(ROLLBACK))
    await store.add_document(doc("B"), chunks(TIMEOUT))
    await store.add_document(doc("P", domain=C), chunks("retention policy"))
    await store.retire_document("B")
    ids = lambda docs: [d.doc_id for d in docs]  # noqa: E731
    assert ids(await store.list_documents()) == ["A", "B", "P"]
    assert ids(await store.list_documents(domain=T)) == ["A", "B"]
    assert ids(await store.list_documents(status=DocStatus.RETIRED)) == ["B"]
    assert ids(await store.list_documents(domain=T, status=DocStatus.ACTIVE)) == ["A"]


async def test_searching_an_empty_domain_returns_an_empty_list(store):
    assert await store.search(C, "anything at all") == []


async def test_closing_twice_is_harmless(store):
    await store.close()
    await store.close()


@pytest.mark.integration
async def test_twenty_concurrent_searches_succeed_with_a_pool_of_four(
    pg_store: PgVectorStoreManager,
):
    await pg_store.add_document(doc("A"), chunks(ROLLBACK))
    results = await asyncio.gather(
        *(pg_store.search(T, "rollctl rollback canary") for _ in range(20))
    )
    assert all(r and r[0].doc_id == "A" for r in results)


# ---- replace_document: atomic, idempotent, one active version -----------------------------


def replace(
    store, text: str, *, version: int = 1, explicit: bool = False, digest: str | None = None
):
    return store.replace_document(
        doc("A", version=version),
        chunks(text),
        content_hash=digest or f"hash-of-{text}",
        explicit_version=explicit,
    )


async def test_the_first_replace_creates_version_one(store):
    result = await replace(store, ROLLBACK)
    assert (result.outcome, result.version, result.retired_versions, result.chunks) == (
        "created",
        1,
        [],
        1,
    )
    assert (await store.get_versions("A"))[0].content_hash == f"hash-of-{ROLLBACK}"


async def test_the_same_content_again_is_unchanged_and_writes_nothing(store):
    await replace(store, ROLLBACK)
    result = await replace(store, ROLLBACK)
    assert (result.outcome, result.version, result.chunks) == ("unchanged", 1, 0)
    assert [d.version for d in await store.get_versions("A")] == [1]


async def test_changed_content_makes_version_two_active_and_retires_version_one(store):
    await replace(store, ROLLBACK)
    result = await replace(store, TIMEOUT)
    assert (result.outcome, result.version, result.retired_versions) == ("new_version", 2, [1])
    versions = await store.get_versions("A")
    assert [(d.version, d.status) for d in versions] == [
        (1, DocStatus.RETIRED),
        (2, DocStatus.ACTIVE),
    ]
    hits = await store.search(T, "rollctl rollback gateway timed out", k=MAX_K)
    assert {h.version for h in hits} == {2}
    assert {h.content for h in hits} == {TIMEOUT}


async def test_an_explicit_stale_or_clashing_version_is_a_conflict(store):
    await replace(store, ROLLBACK)
    await replace(store, TIMEOUT)  # now version 2
    with pytest.raises(DocumentConflict, match="version 2 already exists"):
        await replace(store, "different", version=2, explicit=True)
    with pytest.raises(DocumentConflict, match="version 1 already exists"):
        await replace(store, "different", version=1, explicit=True)
    await replace(store, "jump ahead", version=5, explicit=True)
    with pytest.raises(DocumentConflict, match="older than the existing version 5"):
        await replace(store, "into the gap", version=3, explicit=True)
    assert [d.version for d in await store.get_versions("A")] == [1, 2, 5]


async def test_an_explicit_version_with_the_same_hash_is_unchanged(store):
    await replace(store, ROLLBACK)
    result = await replace(store, ROLLBACK, version=1, explicit=True)
    assert result.outcome == "unchanged"


async def test_an_explicit_newer_version_is_used(store):
    await replace(store, ROLLBACK)
    result = await replace(store, TIMEOUT, version=5, explicit=True)
    assert (result.version, result.retired_versions) == (5, [1])


async def test_content_of_a_retired_document_is_new_again_after_a_retire(store):
    await replace(store, ROLLBACK)
    await store.retire_document("A")
    result = await replace(store, ROLLBACK)
    assert (result.outcome, result.version) == ("new_version", 2)
    assert await doc_ids(store, "rollctl rollback canary") == ["A"]


async def test_a_second_active_version_through_add_document_is_a_conflict(store):
    await store.add_document(doc("A", version=1), chunks(ROLLBACK))
    with pytest.raises(DocumentConflict):
        await store.add_document(doc("A", version=2), chunks(TIMEOUT))


async def test_get_versions_of_an_unknown_document_is_empty(store):
    assert await store.get_versions("NOPE") == []


async def test_a_chunk_is_found_by_id_also_after_its_document_was_retired(store):
    await replace(store, ROLLBACK)
    hit = (await store.search(T, "rollctl rollback canary"))[0]
    found = await store.get_chunk(hit.chunk_id)
    assert (found.doc_id, found.version, found.document_status) == ("A", 1, DocStatus.ACTIVE)
    assert found.content == ROLLBACK
    assert found.domain == T
    await replace(store, TIMEOUT)  # retires version 1
    old = await store.get_chunk(hit.chunk_id)
    assert old.document_status == DocStatus.RETIRED
    assert old.version == 1


async def test_an_unknown_chunk_id_is_none(store):
    assert await store.get_chunk(uuid4()) is None


async def test_concurrent_replaces_of_one_document_give_distinct_versions_and_one_active(store):
    results = await asyncio.gather(*(replace(store, f"content number {n}") for n in range(5)))
    assert sorted(r.version for r in results) == [1, 2, 3, 4, 5]
    versions = await store.get_versions("A")
    assert [d.version for d in versions] == [1, 2, 3, 4, 5]
    assert [d.version for d in versions if d.status == DocStatus.ACTIVE] == [5]


# ---- probing: the best chunk of each domain for one question ----------------------------------


async def test_a_probe_gives_the_best_chunk_of_every_domain_and_none_for_an_empty_one(store):
    await store.add_document(doc("A"), chunks(ROLLBACK, TIMEOUT))
    await store.add_document(doc("S", domain=C), chunks("two approvals are required for a change"))
    found = await store.probe("rollctl rollback canary", [T, C, Domain.BUSINESS])
    assert list(found) == [T, C, Domain.BUSINESS]
    assert found[T] is not None
    assert found[T].doc_id == "A"
    assert found[C] is not None
    assert found[C].doc_id == "S"
    assert found[T].similarity > found[C].similarity  # the question is about a rollback
    assert found[Domain.BUSINESS] is None  # nothing stored there


async def test_a_probe_agrees_with_a_dense_search_and_ignores_retired_documents(store):
    await store.add_document(doc("A"), chunks(ROLLBACK))
    await store.add_document(doc("B"), chunks(TIMEOUT))
    [top] = await store.search(T, "ERR5021 gateway timed out", k=1, mode=SearchMode.DENSE)
    hit = (await store.probe("ERR5021 gateway timed out", [T]))[T]
    assert hit is not None
    assert (hit.doc_id, hit.similarity) == (top.doc_id, pytest.approx(top.similarity))
    await store.retire_document("B")
    after = (await store.probe("ERR5021 gateway timed out", [T]))[T]
    assert after is not None
    assert after.doc_id == "A"


async def test_a_probe_lists_each_domain_once_and_refuses_an_empty_question(store):
    await store.add_document(doc("A"), chunks(ROLLBACK))
    assert list(await store.probe("rollctl rollback", [T, T])) == [T]
    assert await store.probe("rollctl rollback", []) == {}
    with pytest.raises(ValueError, match="query must not be empty"):
        await store.probe("   ", [T])
