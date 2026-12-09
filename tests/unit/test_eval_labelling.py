import itertools

import pytest

from rag_system.evaluation.cache import ResponseCache
from rag_system.evaluation.cards import FileTextSource
from rag_system.evaluation.labelling import (
    Judge,
    Label,
    SectionRef,
    StoreEvidence,
    estimate_labels,
    label_candidates,
    map_sections,
)
from rag_system.evaluation.llm_calls import CachedLlm
from rag_system.evaluation.questions import CandidateQuestion
from rag_system.models import Domain, chunk_uuid
from tests.eval_fakes import ScriptedBackend, corpus_with_cards, judge_answer
from tests.fakes import CannedRetriever


def candidate(**changes):
    fields = {
        "id": "c1",
        "question": "paraphrase: undoing yesterday's rollout, what is the quickest way?",
        "qtype": "paraphrase",
        "persona": "engineer",
        "source_doc_ids": ["TECH-A-001"],
        "target_doc_ids": ["TECH-A-001"],
        "expected_domains": [Domain.TECHNICAL],
        "expected_behaviour": "answer",
    }
    return CandidateQuestion.model_validate(fields | changes)


@pytest.fixture
async def world(tmp_path):
    _, records, _ = await corpus_with_cards(tmp_path)
    return StoreEvidence(records, FileTextSource(), CannedRetriever()), records


_caches = itertools.count()


def judge(backend, tmp_path, evidence):
    # a cache of its own: two judges with different scripts must not share answers
    cache = ResponseCache(tmp_path / f"cache-{next(_caches)}")
    llm = CachedLlm(backend, cache, model="judge-m", effort="low")
    return Judge(llm, evidence)


# --- the section-to-chunk mapping --------------------------------------------------------------


async def test_a_section_maps_to_the_chunk_ids_the_store_uses(world):
    evidence, _ = world
    doc = evidence.doc("TECH-A-001")
    support, problems = map_sections(
        [SectionRef(doc_id="TECH-A-001", section="Rollback > Manual steps")], [doc]
    )
    assert problems == []
    (found,) = support
    assert found.section == "Rollback > Manual steps"
    assert found.chunk_ids == [str(chunk_uuid("TECH-A-001", 1, 2))]  # the third chunk
    assert "rollctl rollback" in found.text


async def test_case_and_spacing_of_a_section_path_are_forgiven(world):
    evidence, _ = world
    doc = evidence.doc("TECH-A-001")
    support, problems = map_sections(
        [SectionRef(doc_id="TECH-A-001", section="rollback>manual  STEPS")], [doc]
    )
    assert problems == []
    assert support[0].section == "Rollback > Manual steps"


async def test_a_section_that_no_longer_exists_is_a_problem(world):
    evidence, _ = world
    doc = evidence.doc("TECH-A-001")
    support, problems = map_sections(
        [
            SectionRef(doc_id="TECH-A-001", section="Removed section"),
            SectionRef(doc_id="BIZ-A-001", section="Limits"),  # a document that was not shown
        ],
        [doc],
    )
    assert support == []
    assert len(problems) == 2
    assert "Removed section" in problems[0]
    assert "BIZ-A-001" in problems[1]


async def test_the_same_section_named_twice_is_mapped_once(world):
    evidence, _ = world
    doc = evidence.doc("TECH-A-001")
    ref = SectionRef(doc_id="TECH-A-001", section="Rollback")
    support, _ = map_sections([ref, ref], [doc])
    assert len(support) == 1


# --- the judge ----------------------------------------------------------------------------------


async def test_a_matching_label_is_ok_and_carries_chunks_and_domains(world, tmp_path):
    evidence, _ = world
    item = await judge(ScriptedBackend(judge_answer()), tmp_path, evidence).label(candidate())
    assert item.status == "ok"
    assert item.reasons == []
    assert item.expected_behaviour == "answer"
    assert item.expected_domains == [Domain.TECHNICAL]
    assert item.key_facts == ["a fact from the document"]
    assert [s.section for s in item.support] == ["Heading"]
    assert item.judge_model == "judge-m"


async def test_the_judge_sees_the_whole_document_and_its_section_list(world, tmp_path):
    evidence, _ = world
    backend = ScriptedBackend(judge_answer())
    await judge(backend, tmp_path, evidence).label(candidate())
    prompt = backend.prompts[0]
    assert "Run rollctl rollback now." in prompt
    assert '<sections doc_id="TECH-A-001">' in prompt
    assert "- Rollback > Manual steps" in prompt
    assert 'authority="official"' in prompt
    assert "paraphrase" not in prompt.split("Question:")[0]  # the writer's intent is not shared


async def test_a_disagreement_on_behaviour_goes_to_review(world, tmp_path):
    evidence, _ = world
    backend = ScriptedBackend(
        judge_answer(
            {"paraphrase": {"answerable": False, "behaviour": "no_evidence", "key_facts": []}}
        )
    )
    item = await judge(backend, tmp_path, evidence).label(candidate())
    assert item.status == "needs_review"
    assert "expected answer, the judge says no_evidence" in item.reasons[0]
    assert item.expected_behaviour == "no_evidence"  # the judge read the documents


async def test_different_domains_go_to_review(world, tmp_path):
    evidence, _ = world
    item = await judge(ScriptedBackend(judge_answer()), tmp_path, evidence).label(
        candidate(expected_domains=[Domain.TECHNICAL, Domain.COMPLIANCE])
    )
    assert item.status == "needs_review"
    assert "domains differ" in item.reasons[0]


async def test_major_ambiguity_rejects_and_minor_is_only_a_note(world, tmp_path):
    evidence, _ = world
    major = await judge(
        ScriptedBackend(
            judge_answer({"paraphrase": {"ambiguity": "major", "notes": "two readings"}})
        ),
        tmp_path,
        evidence,
    ).label(candidate())
    assert major.status == "rejected"
    assert "two readings" in major.reasons[0]
    minor = await judge(
        ScriptedBackend(judge_answer({"paraphrase": {"ambiguity": "minor", "notes": "vague"}})),
        tmp_path,
        evidence,
    ).label(candidate(id="c2"))
    assert minor.status == "ok"
    assert minor.label is not None
    assert minor.label.ambiguity == "minor"


async def test_an_answer_without_key_facts_is_rejected(world, tmp_path):
    evidence, _ = world
    item = await judge(
        ScriptedBackend(judge_answer({"paraphrase": {"key_facts": []}})), tmp_path, evidence
    ).label(candidate())
    assert item.status == "rejected"


async def test_a_person_s_key_facts_replace_the_judge_s(world, tmp_path):
    evidence, _ = world
    item = await judge(ScriptedBackend(judge_answer()), tmp_path, evidence).label(
        candidate(source="handwritten", key_facts=["mine"])
    )
    assert item.key_facts == ["mine"]


async def test_an_unknown_section_is_retried_once_with_the_valid_paths_named(world, tmp_path):
    evidence, _ = world
    calls = []

    def answer(prompt):
        calls.append(prompt)
        section = "Made up" if len(calls) == 1 else "Rollback"
        return Label(
            answerable=True,
            behaviour="answer",
            supporting_sections=[SectionRef(doc_id="TECH-A-001", section=section)],
            key_facts=["f"],
            ambiguity="none",
            notes="",
        )

    item = await judge(ScriptedBackend(answer), tmp_path, evidence).label(candidate())
    assert item.status == "ok"
    assert len(calls) == 2
    assert "Made up" in calls[1].splitlines()[-1]


async def test_an_unknown_section_twice_is_rejected(world, tmp_path):
    evidence, _ = world
    backend = ScriptedBackend(
        lambda p: Label(
            answerable=True,
            behaviour="answer",
            supporting_sections=[SectionRef(doc_id="TECH-A-001", section="Made up")],
            key_facts=["f"],
            ambiguity="none",
            notes="",
        )
    )
    item = await judge(backend, tmp_path, evidence).label(candidate())
    assert item.status == "rejected"
    assert "Made up" in item.reasons[0]
    assert len(backend.prompts) == 2


async def test_an_answer_that_cites_nothing_is_retried_then_rejected(world, tmp_path):
    evidence, _ = world
    backend = ScriptedBackend(
        lambda p: Label(
            answerable=True, behaviour="answer", key_facts=["f"], ambiguity="none", notes=""
        )
    )
    item = await judge(backend, tmp_path, evidence).label(candidate())
    assert item.status == "rejected"
    assert "supporting_sections" in item.reasons[0]


async def test_inconsistent_answerable_flag_goes_to_review(world, tmp_path):
    evidence, _ = world
    item = await judge(
        ScriptedBackend(judge_answer({"paraphrase": {"answerable": False}})), tmp_path, evidence
    ).label(candidate())
    assert item.status == "needs_review"
    assert "answerable=False" in item.reasons[0]


async def test_a_conflict_keeps_the_winner_the_pair_defined(world, tmp_path):
    evidence, _ = world
    cand = candidate(
        question="conflict: how many signatures",
        qtype="conflict",
        source_doc_ids=["BIZ-A-001", "CMP-A-001"],
        expected_domains=[Domain.BUSINESS, Domain.COMPLIANCE],
        expected_behaviour="conflict",
        expected_winner_doc_id="CMP-A-001",
    )
    item = await judge(ScriptedBackend(judge_answer()), tmp_path, evidence).label(cand)
    assert item.status == "ok"
    assert item.expected_winner_doc_id == "CMP-A-001"
    wrong = await judge(
        ScriptedBackend(judge_answer({"conflict": {"behaviour": "answer"}})), tmp_path, evidence
    ).label(cand.model_copy(update={"id": "c2"}))
    assert wrong.expected_winner_doc_id is None  # no conflict, no winner


async def test_an_unanswerable_question_is_checked_against_the_search_results(world, tmp_path):
    from rag_system.models import Authority, RetrievedChunk  # noqa: PLC0415

    _, records = world
    hit = RetrievedChunk(
        chunk_id=chunk_uuid("BIZ-A-001", 1, 0),
        doc_id="BIZ-A-001",
        version=1,
        title="t",
        section="Purchases",
        content="x",
        authority=Authority.OFFICIAL,
        score=0.5,
    )
    retriever = CannedRetriever({Domain.BUSINESS: [hit]})
    evidence = StoreEvidence(records, FileTextSource(), retriever)
    backend = ScriptedBackend(judge_answer())
    cand = candidate(
        question="unanswerable: parking permit",
        qtype="unanswerable",
        source_doc_ids=[],
        target_doc_ids=[],
        expected_domains=[Domain.BUSINESS],
        expected_behaviour="no_evidence",
    )
    item = await judge(backend, tmp_path, evidence).label(cand)
    assert {c["domain"] for c in retriever.search_calls} == set(Domain)  # not just the expected one
    assert "Above 5000 EUR needs the director" in backend.prompts[0]  # the found document is shown
    assert item.status == "ok"
    assert item.expected_domains == [Domain.BUSINESS]
    assert item.support == []


async def test_a_question_without_a_named_document_searches_every_domain(world, tmp_path):
    _, records = world
    retriever = CannedRetriever()
    evidence = StoreEvidence(records, FileTextSource(), retriever)
    docs = await evidence.documents(
        candidate(source_doc_ids=[], expected_domains=[Domain.BUSINESS])
    )
    assert docs == []
    assert {c["domain"] for c in retriever.search_calls} == set(Domain)


async def test_labelling_reports_a_failing_item_and_keeps_going(world, tmp_path):
    evidence, _ = world

    def answer(prompt):
        return RuntimeError("down") if "b-question" in prompt else judge_answer()(prompt)

    report = await label_candidates(
        [candidate(id="a"), candidate(id="b", question="b-question")],
        judge(ScriptedBackend(answer), tmp_path, evidence),
    )
    assert [i.id for i in report.items] == ["a"]
    assert set(report.failed) == {"b"}
    assert not report.ok


async def test_the_estimate_counts_a_call_per_question(world):
    evidence, _ = world
    calls, tokens = estimate_labels([candidate(), candidate(id="c2", source_doc_ids=[])], evidence)
    assert calls == 2
    assert tokens > 0
