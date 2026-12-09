"""The answer judge: scripted verdicts give the right scores, and failures stay failures."""

import pytest

from rag_system.evaluation.cache import ResponseCache
from rag_system.evaluation.judge import (
    AnswerJudge,
    AnswerVerdict,
    JudgeError,
    answer_sentences,
    needs_judge,
)
from rag_system.evaluation.llm_calls import CachedLlm
from rag_system.evaluation.metrics import fact_recall, faithfulness
from tests.eval_fakes import ScriptedBackend
from tests.eval_run_fakes import make_item, make_record, no_evidence_item, verdict

ANSWER = (
    "The service rolls back with the rollctl command now. [1] "
    "An approval is needed from the on-call engineer first.\n\n"
    "Not confirmed for compliance: the evidence found was too weak to state reliably. "
    "Please contact the owner."
)


def make_judge(tmp_path, answer):
    backend = ScriptedBackend(answer)
    llm = CachedLlm(backend, ResponseCache(tmp_path), model="judge-m", effort=None)
    return AnswerJudge(llm), backend


def test_the_closing_lines_are_not_sentences_of_the_answer():
    sentences = answer_sentences(ANSWER)
    assert [m for _, m in sentences] == [[1], []]
    assert all("Not confirmed" not in s for s, _ in sentences)


async def test_scripted_verdicts_give_fact_recall_and_faithfulness(tmp_path):
    judge, backend = make_judge(tmp_path, lambda prompt: verdict(["present", "partial"], [True]))
    record = make_record(answer=ANSWER)
    result = await judge.score(make_item(), record)
    record.judge = result
    assert fact_recall(record) == 0.75
    # two sentences, only the cited one can be supported
    assert faithfulness(record) == 0.5
    assert [s.supported for s in result.sentences] == [True, False]
    assert "rollctl" in backend.prompts[0]
    assert "S0 [1]" in backend.prompts[0]


async def test_a_sentence_without_a_marker_is_never_sent_and_never_supported(tmp_path):
    judge, backend = make_judge(tmp_path, lambda prompt: verdict(["present", "present"], [True]))
    result = await judge.score(make_item(), make_record(answer=ANSWER))
    assert (
        "An approval is needed" not in backend.prompts[0].split("SENTENCES:")[1].split("SOURCES")[0]
    )
    assert result.sentences[1].supported is False


async def test_an_incomplete_verdict_raises(tmp_path):
    judge, _ = make_judge(tmp_path, lambda prompt: AnswerVerdict(facts=[], sentences=[]))
    with pytest.raises(JudgeError):
        await judge.score(make_item(), make_record(answer=ANSWER))


async def test_a_provider_error_propagates_for_the_runner_to_record(tmp_path):
    judge, _ = make_judge(tmp_path, lambda prompt: RuntimeError("down"))
    with pytest.raises(RuntimeError):
        await judge.score(make_item(), make_record(answer=ANSWER))


async def test_the_conflict_winner_is_named_to_the_judge(tmp_path):
    judge, backend = make_judge(
        tmp_path, lambda prompt: verdict(["present", "present"], [True], follows_winner=True)
    )
    item = make_item(
        qtype="conflict", expected_behaviour="conflict", expected_winner_doc_id="SEC-9"
    )
    result = await judge.score(item, make_record(answer=ANSWER))
    assert "correct version is the one in SEC-9" in backend.prompts[0]
    assert result.follows_winner is True


async def test_a_conflict_verdict_must_say_whether_the_winner_is_followed(tmp_path):
    judge, _ = make_judge(tmp_path, lambda prompt: verdict(["present", "present"], [True]))
    item = make_item(
        qtype="conflict", expected_behaviour="conflict", expected_winner_doc_id="SEC-9"
    )
    with pytest.raises(JudgeError, match="follows the winner"):
        await judge.score(item, make_record(answer=ANSWER))


async def test_the_same_answer_is_graded_once(tmp_path):
    judge, backend = make_judge(tmp_path, lambda prompt: verdict(["present", "present"], [True]))
    for _ in range(2):
        await judge.score(make_item(), make_record(answer=ANSWER))
    assert len(backend.prompts) == 1


def test_only_answers_with_facts_and_citations_are_judged():
    assert needs_judge(make_item(), make_record())
    assert not needs_judge(make_item(), make_record(citations=[]))
    assert not needs_judge(no_evidence_item(), make_record())
    assert not needs_judge(make_item(), make_record(error="timeout"))
