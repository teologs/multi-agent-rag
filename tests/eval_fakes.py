"""Test doubles for the evaluation package: a scripted model backend and a document fixture."""

import hashlib
import re
from collections.abc import Callable
from pathlib import Path

from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from rag_system.evaluation.cards import CardDraft
from rag_system.evaluation.dataset import CardStore, DocCard
from rag_system.evaluation.labelling import Checks, Label, LabelledItem, SectionRef, SupportEvidence
from rag_system.evaluation.llm_calls import BackendReply, Usage
from rag_system.evaluation.questions import CandidateQuestion, QuestionDraft
from rag_system.knowledge_base import KnowledgeBaseService
from rag_system.models import DocumentRecord, Domain
from rag_system.prompts import render_prompt
from tests.fakes import InMemoryVectorStore

ABSTRACT = (
    "This page explains how a team gets a change into production safely. It names who has to "
    "agree beforehand, what evidence is kept afterwards and how a faulty release is reversed."
)


def good_draft(**changes: object) -> CardDraft:
    """A draft that passes validation; ``changes`` override single fields."""
    fields = {
        "abstract": ABSTRACT,
        "topics": ["change approval", "release safety", "rollback"],
        "entities": ["SEC-POL-009"],
        "audience": "engineers who ship changes",
    }
    return CardDraft.model_validate(fields | changes)


class ScriptedBackend:
    """Answers each call from a function of the prompt text and records every call."""

    def __init__(self, answer: Callable[[str], BaseModel | Exception] | None = None) -> None:
        self.answer = answer or (lambda prompt: good_draft())
        self.prompts: list[str] = []

    async def ask[T: BaseModel](
        self, messages: list[BaseMessage], schema: type[T]
    ) -> BackendReply[T]:
        prompt = render_prompt(messages)
        self.prompts.append(prompt)
        result = self.answer(prompt)
        if isinstance(result, Exception):
            raise result
        assert isinstance(result, schema)
        return BackendReply(result, Usage(100, 20))


class NoCallsBackend:
    """Fails on any call: proves a code path makes none."""

    async def ask[T: BaseModel](
        self, messages: list[BaseMessage], schema: type[T]
    ) -> BackendReply[T]:
        raise AssertionError("no model call was expected")


def document_text(doc_id: str, domain: str = "technical", body: str = "Body text.") -> str:
    """A small valid document file."""
    return (
        f"---\ndoc_id: {doc_id}\ntitle: Title of {doc_id}\ndomain: {domain}\n"
        f"effective_date: 2025-01-01\n---\n# Heading\n\n{body}\n"
    )


async def load_documents(
    directory: Path, documents: dict[str, str]
) -> tuple[KnowledgeBaseService, list[DocumentRecord]]:
    """Write ``documents`` (doc_id -> file text) under ``directory`` and load them into a store."""
    service = KnowledgeBaseService(InMemoryVectorStore())
    for doc_id, text in documents.items():
        path = directory / f"{doc_id}.md"
        path.write_text(text, encoding="utf-8")
        await service.upsert(text, source=str(path), honor_version=False)
    return service, await service.list()


# ---- the question-set steps -------------------------------------------------------------------

QUOTA_YAML = """\
seed: 7
personas:
  technical: [engineer]
  business: [manager]
  compliance: [officer]
  general: [employee]
per_domain: {paraphrase: 1}
overall: {multi_domain: 1, conflict: 1, cross_domain_rule: 1, unanswerable: 1,
          false_premise: 1, out_of_scope: 1}
multi_domain_sets: [{id: md, docs: [TECH-A-001, CMP-A-001]}]
conflict_pairs: [{id: cf, docs: [BIZ-A-001, CMP-A-001], winner: CMP-A-001}]
cross_domain_pairs: [{id: xd, docs: [CMP-A-001, TECH-A-001]}]
false_premise_docs: [BIZ-A-001]
out_of_scope_themes: [weather]
"""

BODIES = {
    "TECH-A-001": (
        "# Rollback\n\nUndo a release.\n\n## Manual steps\n\nRun rollctl rollback now.\n"
    ),
    "BIZ-A-001": (
        "# Purchases\n\nBuying things.\n\n## Limits\n\nAbove 5000 EUR needs the director.\n"
    ),
    "CMP-A-001": (
        "# Approvals\n\nChanges need approval.\n\n## Rule\n\nTwo approvals are required.\n"
    ),
}
DOMAIN_OF = {"TECH": "technical", "BIZ": "business", "CMP": "compliance"}


def _tag(*parts: object) -> str:
    return hashlib.md5("|".join(map(str, parts)).encode(), usedforsecurity=False).hexdigest()[:6]


def question_answer(prompt: str) -> BaseModel | Exception:
    """A question model that writes a distinct question per job (and names every card shown).

    The words are made-up tags, so two questions never look alike to the duplicate check.
    """
    ids = re.findall(r"doc_id: (\S+)", prompt)
    kind = re.search(r"Question type: (\w+)", prompt)
    assert kind
    words = " ".join(f"w{_tag(kind[1], ids, n)}" for n in range(5))
    return QuestionDraft(question=f"{kind[1]}: {words}", target_doc_ids=ids)


def judge_answer(overrides: dict[str, dict[str, object]] | None = None):
    """A judge that cites the first section of every document shown, unless told otherwise.

    ``overrides`` maps a question prefix (up to the colon) to fields of the label.
    """

    def answer(prompt: str) -> BaseModel | Exception:
        question = re.search(r"Question: (.*)", prompt)
        assert question
        kind = question[1].split(":")[0]
        sections = re.findall(r'<sections doc_id="([^"]+)">\n- ([^\n]+)', prompt)
        fields: dict[str, object] = {
            "answerable": True,
            "behaviour": "answer",
            "supporting_sections": [SectionRef(doc_id=d, section=s) for d, s in sections],
            "key_facts": ["a fact from the document"],
            "ambiguity": "none",
            "notes": "ok",
        }
        defaults: dict[str, dict[str, object]] = {
            "unanswerable": {"answerable": False, "behaviour": "no_evidence", "key_facts": []},
            "out_of_scope": {"answerable": False, "behaviour": "out_of_scope", "key_facts": []},
            "conflict": {"behaviour": "conflict"},
        }
        fields |= defaults.get(kind, {})
        fields |= (overrides or {}).get(kind, {})
        if fields["behaviour"] in ("no_evidence", "out_of_scope"):
            fields["supporting_sections"] = []
        return Label.model_validate(fields)

    return answer


async def corpus_with_cards(directory: Path, card_model: str = "card-m"):
    """Three documents in a store, and a current card for each. Returns service, records, store."""
    docs = {
        doc_id: document_text(doc_id, DOMAIN_OF[doc_id.split("-")[0]], body=BODIES[doc_id])
        for doc_id in BODIES
    }
    docs_dir = directory / "docs"
    docs_dir.mkdir(exist_ok=True)
    service, records = await load_documents(docs_dir, docs)
    store = CardStore(directory / "cards")
    for r in records:
        store.save(
            DocCard(
                doc_id=r.doc_id,
                version=r.version,
                content_hash=r.content_hash or "x",
                domain=r.domain,
                title=r.title,
                abstract=ABSTRACT,
                topics=["one topic", "second topic", "third topic"],
                entities=[r.doc_id],
                audience="staff",
                card_model=card_model,
            )
        )
    return service, records, store


def labelled_item(item_id: str, question: str | None = None, **changes: object) -> LabelledItem:
    """A labelled, filtered item that passes every check; ``changes`` override its fields."""
    candidate = CandidateQuestion(
        id=item_id,
        question=question or f"how does the process for {item_id} work in practice",
        qtype="paraphrase",
        persona="engineer",
        expected_domains=[Domain.COMPLIANCE],
        expected_behaviour="answer",
        source_doc_ids=["CMP-A-001"],
        target_doc_ids=["CMP-A-001"],
    )
    fields: dict[str, object] = {
        "candidate": candidate,
        "label": Label(
            answerable=True, behaviour="answer", ambiguity="none", notes="a note", key_facts=["f"]
        ),
        "support": [
            SupportEvidence(
                doc_id="CMP-A-001",
                version=1,
                section="Rule",
                chunk_ids=["c-1"],
                text="Two approvals are required.",
            )
        ],
        "expected_behaviour": "answer",
        "expected_domains": [Domain.COMPLIANCE],
        "key_facts": ["two approvals are required"],
        "status": "ok",
        "judge_model": "judge-m",
        "checks": Checks(applied=True, overlap=0.25, words=9),
    }
    return LabelledItem.model_validate(fields | changes)
