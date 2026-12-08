"""Search reflects updates: a replaced document is cited at its new version, a retired one not."""

from uuid import UUID

from rag_system.knowledge_base import KnowledgeBaseService
from rag_system.models import DocStatus, Domain
from tests.fakes import InMemoryVectorStore
from tests.flow.cases import answer, classify, relevant, text
from tests.flow.scripted import FlowHarness, FlowScript
from tests.unit.test_knowledge_base import CHANGED, DOC

QUESTION = "How long do I watch the error rate after a canary release?"


def harness(store: InMemoryVectorStore, asks: int) -> FlowHarness:
    """Scripted models for ``asks`` runs over the real in-memory store."""
    claim = ("Watch the error rate after a canary release.", ["c1"])
    script = FlowScript(
        classifier=[classify((Domain.TECHNICAL, QUESTION))] * asks,
        grader={Domain.TECHNICAL: [relevant("c1")] * asks},
        generator={Domain.TECHNICAL: [answer(claim)] * asks},
        synthesizer=[text("Watch the error rate [1].")] * asks,
    )
    return FlowHarness(script, store)


async def test_a_replaced_document_is_cited_at_its_new_version_and_the_old_one_never():
    store = InMemoryVectorStore()
    service = KnowledgeBaseService(store)
    await service.upsert(DOC, source="test")
    first = await harness(store, 1).ask(QUESTION)
    assert [(c.doc_id, c.version) for c in first.citations] == [("TECH-NEW-001", 1)]

    await service.upsert(CHANGED, source="test")
    second = await harness(store, 1).ask(QUESTION)
    assert [(c.doc_id, c.version) for c in second.citations] == [("TECH-NEW-001", 2)]
    assert "fifteen minutes" in second.citations[0].snippet


async def test_a_retired_document_is_no_evidence_and_escalated_but_its_old_citation_resolves():
    store = InMemoryVectorStore()
    service = KnowledgeBaseService(store)
    await service.upsert(DOC, source="test")
    before = await harness(store, 1).ask(QUESTION)
    old_chunk = before.citations[0].chunk_id

    await service.retire("TECH-NEW-001")
    script = FlowScript(classifier=[classify((Domain.TECHNICAL, QUESTION))])
    after = await FlowHarness(script, store).ask(QUESTION)

    assert [d.status for d in after.domains] == ["no_evidence"]
    assert after.citations == []
    assert [(i.domain, i.reason) for i in after.escalation.items] == [("technical", "no_evidence")]
    chunk = await service.get_chunk(UUID(old_chunk))
    assert (chunk.version, chunk.document_status) == (1, DocStatus.RETIRED)
