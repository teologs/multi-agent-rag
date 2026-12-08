"""Knowledge-update scenarios S43-S49: documents change without losing consistency."""

import asyncio
from uuid import UUID

from rag_system.db import create_pool
from rag_system.demo import DEMO_DOC_ID, DEMO_DOCUMENT_V1, DEMO_DOCUMENT_V2, DEMO_QUESTION
from rag_system.errors import DocumentNotFound, EmbeddingUnavailable
from rag_system.knowledge_base import KnowledgeBaseService
from rag_system.models import DocStatus
from rag_system.scenario_checks.base import (
    SIMULATED,
    DownEmbeddings,
    Outcome,
    ScenarioContext,
    api_client,
    check,
    error_of,
)
from rag_system.vector_store import PgVectorStoreManager

SOURCE = "notebook"
CONCURRENT_DOC = "TECH-DEMO-002"
OUTAGE_DOC = "TECH-DEMO-003"
TEMPLATE = DEMO_DOCUMENT_V1.replace("TECH-DEMO-001", "{doc_id}").replace("64", "{mb}")


async def fresh(ctx: ScenarioContext, doc_id: str = DEMO_DOC_ID) -> None:
    """Remove every version of a demo document (nothing to do when it does not exist)."""
    try:
        await ctx.service.delete(doc_id)
    except DocumentNotFound:
        return


@check("S43")
async def same_content_again(ctx: ScenarioContext) -> Outcome:
    """Sending the same document again changes nothing and embeds nothing."""
    await fresh(ctx)
    first = await ctx.service.upsert(DEMO_DOCUMENT_V1, source=SOURCE)
    second = await ctx.service.upsert(DEMO_DOCUMENT_V1, source=SOURCE)
    return Outcome(
        (first.outcome, second.outcome) == ("created", "unchanged") and second.version == 1,
        f"first {first.outcome} (version {first.version}); second {second.outcome} "
        f"(version {second.version}, nothing retired: {second.retired_versions == []})",
    )


@check("S44")
async def changed_content(ctx: ScenarioContext) -> Outcome:
    """Changed content is a new version; the old one is retired at the same moment."""
    await fresh(ctx)
    await ctx.service.upsert(DEMO_DOCUMENT_V1, source=SOURCE)
    second = await ctx.service.upsert(DEMO_DOCUMENT_V2, source=SOURCE)
    versions = {v.version: v.status for v in await ctx.service.get(DEMO_DOC_ID)}
    return Outcome(
        second.outcome == "new_version" and versions == {1: DocStatus.RETIRED, 2: DocStatus.ACTIVE},
        f"outcome {second.outcome}; versions {{v: s.value}} = "
        f"{ {v: s.value for v, s in versions.items()} }",
    )


@check("S45")
async def five_concurrent_writes(ctx: ScenarioContext) -> Outcome:
    """Five writers at once: versions without gaps, exactly one active."""
    await fresh(ctx, CONCURRENT_DOC)
    texts = [TEMPLATE.format(doc_id=CONCURRENT_DOC, mb=mb) for mb in (10, 20, 30, 40, 50)]
    results = await asyncio.gather(*(ctx.service.upsert(t, source=SOURCE) for t in texts))
    versions = await ctx.service.get(CONCURRENT_DOC)
    active = [v.version for v in versions if v.status == DocStatus.ACTIVE]
    numbers = sorted(v.version for v in versions)
    await fresh(ctx, CONCURRENT_DOC)
    return Outcome(
        numbers == [1, 2, 3, 4, 5] and len(active) == 1,
        f"{len(results)} writes gave versions {numbers}; active: {active}",
    )


async def demo_sequence(ctx: ScenarioContext) -> dict[str, object]:
    """Ask the demo question at version 1, replace the document, ask again (shared by S46, S47)."""
    if "update-sequence" not in ctx.cache:
        await fresh(ctx)
        await ctx.service.upsert(DEMO_DOCUMENT_V1, source=SOURCE)
        before = await ctx.ask(DEMO_QUESTION)
        await ctx.service.upsert(DEMO_DOCUMENT_V2, source=SOURCE)
        after = await ctx.ask(DEMO_QUESTION)
        ctx.cache["update-sequence"] = {"before": before, "after": after}
    sequence: dict[str, object] = ctx.cache["update-sequence"]
    return sequence


@check("S47")
async def replaced_document_is_cited_at_its_new_version(ctx: ScenarioContext) -> Outcome:
    """After the update the answer cites version 2 of the document, never version 1."""
    sequence = await demo_sequence(ctx)
    cited = {
        name: sorted((c.doc_id, c.version) for c in getattr(sequence[name], "citations", []))
        for name in ("before", "after")
    }
    ok = (DEMO_DOC_ID, 1) in cited["before"] and cited["after"] == [(DEMO_DOC_ID, 2)]
    return Outcome(ok, f"cited before the update {cited['before']}; after it {cited['after']}")


@check("S46")
async def retired_citation_still_resolves(ctx: ScenarioContext) -> Outcome:
    """A citation from before the update still opens its chunk, marked as retired."""
    sequence = await demo_sequence(ctx)
    old = next((c for c in getattr(sequence["before"], "citations", []) if c.version == 1), None)
    if old is None:
        return Outcome(False, "the first answer did not cite version 1")
    chunk = await ctx.service.get_chunk(UUID(old.chunk_id))
    return Outcome(
        chunk.document_status == DocStatus.RETIRED and chunk.version == 1,
        f"chunk of {chunk.doc_id} version {chunk.version} resolves with status "
        f"{chunk.document_status.value}",
    )


@check("S48")
async def stale_explicit_version(ctx: ScenarioContext) -> Outcome:
    """Claiming an old version number for new content is a 409."""
    await fresh(ctx)
    await ctx.service.upsert(DEMO_DOCUMENT_V1, source=SOURCE)
    stale = DEMO_DOCUMENT_V2.replace("domain: technical", "domain: technical\nversion: 1")
    secret = ctx.settings.admin_api_key
    async with api_client(admin_key=secret.get_secret_value() if secret else None) as client:
        response = await client.post(
            "/documents", content=stale, headers={"Content-Type": "text/markdown"}
        )
    return Outcome(
        response.status_code == 409,
        f"HTTP {response.status_code}, code {error_of(response).get('code')}",
    )


@check("S49")
async def embedding_fails_during_an_update(ctx: ScenarioContext) -> Outcome:
    """If the embedding service fails the store is left exactly as it was."""
    pool = await create_pool(ctx.settings.postgres_dsn)
    try:
        store = PgVectorStoreManager(pool, DownEmbeddings())
        service = KnowledgeBaseService(store)
        text = TEMPLATE.format(doc_id=OUTAGE_DOC, mb=1)
        try:
            await service.upsert(text, source=SOURCE)
        except EmbeddingUnavailable:
            pass
        else:
            return Outcome(False, "the update did not fail")
        try:
            await service.get(OUTAGE_DOC)
        except DocumentNotFound:
            return Outcome(True, f"{SIMULATED}: the update failed and {OUTAGE_DOC} does not exist")
        return Outcome(False, f"{OUTAGE_DOC} was stored although embedding failed")
    finally:
        await pool.close()
