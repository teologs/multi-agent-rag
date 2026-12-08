"""Conflict detection with scripted models: skip rules, validation and failure containment."""

import asyncio
from datetime import date

import pytest
from langchain_core.runnables import RunnableLambda

from rag_system.conflicts import (
    MAX_CONFLICTS,
    ConflictDetector,
    DetectedConflict,
    DetectedConflicts,
    answered_claims,
    render_statements,
)
from rag_system.schemas import Citation, Claim, DomainAnswer
from tests.flow.scripted import ScriptedModel


def cite(doc_id: str, *, authority="official", effective=date(2025, 1, 1)) -> Citation:
    return Citation(
        chunk_id=f"chunk-{doc_id}",
        doc_id=doc_id,
        version=1,
        title=f"Title {doc_id}",
        section="Section",
        authority=authority,
        snippet="",
        effective_date=effective,
    )


def domain_answer(domain: str, *claims: tuple[str, str], status="answered") -> DomainAnswer:
    return DomainAnswer(
        domain=domain,
        sub_query="q",
        status=status,
        answer="a",
        claims=[
            Claim(claim_id=f"{domain}:{n}", text=text, citations=[cite(doc)])
            for n, (text, doc) in enumerate(claims)
        ],
    )


TWO_DOCS = [
    domain_answer("technical", ("One reviewer is enough.", "TECH-WIKI-001")),
    domain_answer("compliance", ("Two approvals are needed.", "SEC-POL-009")),
]


def conflict(*ids: str, topic="reviewers") -> DetectedConflict:
    return DetectedConflict(topic=topic, claim_ids=list(ids), explanation="they disagree")


def detector(*responses, timeout_s=15.0) -> tuple[ConflictDetector, ScriptedModel]:
    model = ScriptedModel(list(responses), "detector")
    return ConflictDetector(model, timeout_s=timeout_s), model


async def test_a_conflict_between_two_documents_is_reported():
    sut, model = detector(DetectedConflicts(conflicts=[conflict("technical:0", "compliance:0")]))
    report = await sut.detect(TWO_DOCS)
    assert report.status == "ok"
    assert [c.claim_ids for c in report.conflicts] == [["technical:0", "compliance:0"]]
    prompt = model.calls[0][1].content
    assert "[technical:0] One reviewer is enough." in prompt
    assert "TECH-WIKI-001" in prompt
    assert "official" in prompt
    assert "2025-01-01" in prompt


@pytest.mark.parametrize(
    ("answers", "detail"),
    [
        ([], "fewer than 2 claims"),
        ([domain_answer("technical", ("Only one claim.", "A"))], "fewer than 2 claims"),
        (
            [domain_answer("technical", ("First.", "A"), ("Second.", "A"))],
            "all claims cite the same document",
        ),
        (
            [
                domain_answer("technical", ("First.", "A")),
                domain_answer("business", ("Second.", "A")),
            ],
            "all claims cite the same document",
        ),
        (
            [
                domain_answer("technical", ("Found.", "A"), ("Found too.", "B"), status="error"),
                domain_answer("business", ("Second.", "C")),
            ],
            "fewer than 2 claims",  # claims of a domain that did not answer do not count
        ),
    ],
)
async def test_the_skip_rules_make_no_call(answers, detail):
    sut, model = detector()  # a scripted model that fails on any call
    report = await sut.detect(answers)
    assert (report.status, report.detail, report.conflicts) == ("skipped", detail, [])
    assert model.calls == []


async def test_unknown_claim_ids_are_removed_and_a_conflict_left_with_one_claim_is_dropped():
    sut, _ = detector(
        DetectedConflicts(
            conflicts=[
                conflict("technical:0", "compliance:0", "invented:9"),
                conflict("technical:0", "invented:1", topic="ghost"),
            ]
        )
    )
    report = await sut.detect(TWO_DOCS)
    assert [(c.topic, c.claim_ids) for c in report.conflicts] == [
        ("reviewers", ["technical:0", "compliance:0"])
    ]


async def test_a_conflict_whose_claims_cite_one_document_is_dropped():
    answers = [
        domain_answer("technical", ("A.", "X"), ("B.", "X")),
        domain_answer("compliance", ("C.", "Y")),
    ]
    sut, _ = detector(DetectedConflicts(conflicts=[conflict("technical:0", "technical:1")]))
    assert (await sut.detect(answers)).conflicts == []


async def test_repeated_ids_count_once():
    sut, _ = detector(DetectedConflicts(conflicts=[conflict("technical:0", "technical:0")]))
    assert (await sut.detect(TWO_DOCS)).conflicts == []


async def test_at_most_five_conflicts_are_kept_in_reported_order():
    many = [conflict("technical:0", "compliance:0", topic=f"t{n}") for n in range(8)]
    sut, _ = detector(DetectedConflicts(conflicts=many))
    report = await sut.detect(TWO_DOCS)
    assert [c.topic for c in report.conflicts] == [f"t{n}" for n in range(MAX_CONFLICTS)]


@pytest.mark.parametrize(
    "response", [RuntimeError("provider down"), ValueError("refusal"), None, "not a schema"]
)
async def test_a_failing_or_malformed_model_gives_a_failed_empty_report(response):
    sut, _ = detector(response)
    report = await sut.detect(TWO_DOCS)
    assert (report.status, report.conflicts) == ("failed", [])


async def test_a_slow_model_times_out_into_a_failed_report():
    async def slow(_):
        await asyncio.sleep(1)
        return DetectedConflicts(conflicts=[])

    sut = ConflictDetector(RunnableLambda(slow), timeout_s=0.01)
    assert (await sut.detect(TWO_DOCS)).status == "failed"


async def test_cancellation_is_not_swallowed():
    async def forever(_):
        await asyncio.sleep(10)

    task = asyncio.create_task(ConflictDetector(RunnableLambda(forever)).detect(TWO_DOCS))
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def test_the_statements_show_unknown_dates_and_every_source():
    answer = domain_answer("technical", ("Text.", "A"))
    answer.claims[0].citations.append(cite("B", authority="wiki", effective=None))
    text = render_statements(answered_claims([answer]))
    assert "A 'Title A'" in text
    assert "(wiki, effective date unknown)" in text
