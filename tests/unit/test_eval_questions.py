import pytest
import yaml

from rag_system.evaluation.cache import ResponseCache
from rag_system.evaluation.dataset import CardStore, build_overview
from rag_system.evaluation.llm_calls import CachedLlm
from rag_system.evaluation.plan import QuotaTable, expand_quota, load_quota
from rag_system.evaluation.questions import (
    QuestionDraft,
    QuestionError,
    QuestionWriter,
    estimate_questions,
    question_prompt,
    write_candidates,
)
from rag_system.models import Domain
from rag_system.prompts import render_prompt
from tests.eval_fakes import BODIES, QUOTA_YAML, ScriptedBackend, corpus_with_cards, question_answer


@pytest.fixture
async def setup(tmp_path):
    _, _, store = await corpus_with_cards(tmp_path)
    cards = CardStore(store.directory).load_all()
    jobs = expand_quota(QuotaTable.model_validate(yaml.safe_load(QUOTA_YAML)), cards)
    return cards, build_overview(cards.values()), jobs


def writer(backend, tmp_path, cards, overview):
    llm = CachedLlm(backend, ResponseCache(tmp_path / "cache"), model="q-m", effort="low")
    return QuestionWriter(llm, cards, overview)


async def test_every_job_gets_a_candidate_with_its_expected_fields(setup, tmp_path):
    cards, overview, jobs = setup
    report = await write_candidates(
        jobs, writer(ScriptedBackend(question_answer), tmp_path, cards, overview)
    )
    assert report.ok
    assert [c.id for c in report.written] == [j.id for j in jobs]  # in job order
    by_id = {c.id: c for c in report.written}
    conflict = by_id["conflict-01"]
    assert conflict.expected_behaviour == "conflict"
    assert conflict.expected_winner_doc_id == "CMP-A-001"
    assert conflict.source_doc_ids == ["BIZ-A-001", "CMP-A-001"]
    assert conflict.expected_domains == [Domain.BUSINESS, Domain.COMPLIANCE]
    assert by_id["unanswerable-01"].target_doc_ids == []
    assert by_id["unanswerable-01"].expected_domains == [Domain.TECHNICAL]
    assert by_id["out_of_scope-01"].expected_domains == []
    assert report.stats.calls == len(jobs)


async def test_the_writer_never_sees_a_document(setup, tmp_path):
    cards, overview, jobs = setup
    backend = ScriptedBackend(question_answer)
    await write_candidates(jobs, writer(backend, tmp_path, cards, overview))
    everything = "\n".join(backend.prompts)
    assert "rollctl rollback" not in everything
    assert all(body.splitlines()[2] not in everything for body in BODIES.values())
    assert "second topic" in everything  # the cards are there


async def test_an_unanswerable_job_gets_the_overview_and_no_card(setup):
    cards, overview, jobs = setup
    job = next(j for j in jobs if j.qtype == "unanswerable")
    prompt = render_prompt(question_prompt(job, cards, overview))
    assert "<overview>" in prompt
    assert "<card>" not in prompt
    assert "technical:" in prompt


async def test_an_out_of_scope_job_gets_neither(setup):
    cards, overview, jobs = setup
    job = next(j for j in jobs if j.qtype == "out_of_scope")
    prompt = render_prompt(question_prompt(job, cards, overview))
    assert "<overview>" not in prompt
    assert "<card>" not in prompt


async def test_target_ids_that_were_not_given_are_dropped(setup, tmp_path):
    cards, overview, jobs = setup
    job = next(j for j in jobs if j.qtype == "false_premise")
    backend = ScriptedBackend(
        lambda p: QuestionDraft(
            question="Is this fine to skip?", target_doc_ids=["SEC-X", "BIZ-A-001"]
        )
    )
    candidate = await writer(backend, tmp_path, cards, overview).write(job)
    assert candidate.target_doc_ids == ["BIZ-A-001"]


async def test_no_valid_target_is_retried_once_then_rejected(setup, tmp_path):
    cards, overview, jobs = setup
    job = next(j for j in jobs if j.qtype == "false_premise")
    backend = ScriptedBackend(
        lambda p: QuestionDraft(question="Is this fine to skip?", target_doc_ids=["NOPE-1"])
    )
    with pytest.raises(QuestionError, match="target_doc_ids"):
        await writer(backend, tmp_path, cards, overview).write(job)
    assert len(backend.prompts) == 2
    assert "BIZ-A-001" in backend.prompts[1].splitlines()[-1]  # the reminder names the cards


async def test_a_retry_can_succeed(setup, tmp_path):
    cards, overview, jobs = setup
    job = next(j for j in jobs if j.qtype == "false_premise")
    answers = iter(["NOPE-1", "BIZ-A-001"])
    backend = ScriptedBackend(
        lambda p: QuestionDraft(question="Is it fine to skip?", target_doc_ids=[next(answers)])
    )
    candidate = await writer(backend, tmp_path, cards, overview).write(job)
    assert candidate.target_doc_ids == ["BIZ-A-001"]


async def test_one_failing_job_does_not_stop_the_others(setup, tmp_path):
    cards, overview, jobs = setup

    def answer(prompt):
        if "Question type: out_of_scope" in prompt:
            return RuntimeError("provider down")
        return question_answer(prompt)

    report = await write_candidates(
        jobs, writer(ScriptedBackend(answer), tmp_path, cards, overview)
    )
    assert not report.ok
    assert set(report.failed) == {"out_of_scope-01"}
    assert len(report.written) == len(jobs) - 1


def test_a_blank_question_is_invalid():
    with pytest.raises(ValueError):  # noqa: PT011
        QuestionDraft(question="  ", target_doc_ids=[])


async def test_the_estimate_counts_one_call_per_job(setup):
    cards, overview, jobs = setup
    calls, tokens = estimate_questions(jobs, cards, overview)
    assert calls == len(jobs)
    assert tokens > 100


async def test_every_real_job_builds_a_prompt():
    real = CardStore().load_all()
    jobs = expand_quota(load_quota(), real)
    overview = build_overview(real.values())
    for job in jobs:
        assert render_prompt(question_prompt(job, real, overview))
