import pytest

from rag_system.evaluation.filters import (
    COPIED,
    NEAR_DUPLICATE,
    NOT_ENGLISH,
    TOO_LONG,
    TOO_SHORT,
    Reference,
    apply_filters,
    ascii_ratio,
    balance_rows,
    content_words,
    lexical_overlap,
    render_balance,
    stem,
    text_problems,
)
from rag_system.evaluation.labelling import Checks, LabelledItem, SupportEvidence
from rag_system.evaluation.plan import GenerationJob
from rag_system.evaluation.questions import CandidateQuestion
from rag_system.models import Domain

CHUNK = (
    "Every change to production needs two approvals before the pipeline may deploy it. "
    "The second reviewer must not be the author."
)


@pytest.mark.parametrize(
    ("question", "limit"),
    [
        ("Every change to production needs two approvals before the pipeline deploys it", 1.0),
        ("What do I need before shipping to prod?", 0.4),
        ("Who has to agree before something goes live?", 0.2),
    ],
)
def test_copied_questions_overlap_more_than_paraphrased_ones(question, limit):
    overlap = lexical_overlap(question, [CHUNK])
    assert overlap is not None
    assert (overlap >= 0.9) if limit == 1.0 else (overlap <= limit)


def test_overlap_ignores_stop_words_case_and_simple_endings():
    assert content_words("The Approvals, approved!") == {"approval", "approv"}
    assert stem("approvals") == stem("approval") == "approval"
    assert stem("ies") == "ies"  # too short to strip
    assert stem("policies") == "policy"
    assert lexical_overlap("approvals", ["Approval"]) == 1.0


def test_overlap_is_none_when_there_is_nothing_to_compare():
    assert lexical_overlap("what is the", [CHUNK]) is None  # only stop words
    assert lexical_overlap("rollback steps", []) is None


@pytest.mark.parametrize(
    ("question", "problems"),
    [
        ("one two three", [TOO_SHORT]),
        ("one two three four", []),
        (" ".join(["word"] * 60), []),
        (" ".join(["word"] * 61), [TOO_LONG]),
        ("Как да върна назад версия на услугата", [NOT_ENGLISH]),
        ("What does ERR-5021 mean for us?", []),
        ("1234 5678 9012 3456", [NOT_ENGLISH]),  # no letters at all
    ],
)
def test_length_and_language_boundaries(question, problems):
    assert text_problems(question) == problems


def test_the_ascii_share_boundary_is_exclusive():
    exactly = "ab cd ef gh i я"  # nine of ten letters are ASCII: exactly 0.9 is not enough
    assert ascii_ratio(exactly) == 0.9
    assert text_problems(exactly) == [NOT_ENGLISH]
    assert text_problems("ab cd ef gh ij k я") == []


def candidate(item_id, question, qtype="paraphrase", source="generated"):
    return CandidateQuestion(
        id=item_id,
        question=question,
        qtype=qtype,
        persona="p",
        expected_domains=[Domain.COMPLIANCE],
        expected_behaviour="answer",
        source=source,
    )


def labelled(  # noqa: PLR0913 - a test builder with one knob per field
    item_id, question, *, qtype="paraphrase", source="generated", status="ok", text=CHUNK
):
    return LabelledItem(
        candidate=candidate(item_id, question, qtype, source),
        label=None,
        support=[SupportEvidence(doc_id="D", version=1, section="S", chunk_ids=["c"], text=text)],
        expected_behaviour="answer",
        expected_domains=[Domain.COMPLIANCE],
        key_facts=["f"],
        status=status,
        judge_model="j",
    )


Q = "Who has to agree before something goes live in production today?"


def run(items, vectors, references=()):
    return {i.id: i for i in apply_filters(items, vectors, references)}


def test_copied_wording_is_rejected_but_not_for_an_exact_id_question():
    copied = "Every change to production needs two approvals before the pipeline may deploy"
    items = [labelled("a", copied), labelled("b", copied, qtype="exact_id")]
    result = run(items, {"a": [1, 0], "b": [0, 1]})
    assert result["a"].checks.rejected_by == [COPIED]
    assert result["a"].standing == "rejected"
    assert result["b"].checks.rejected_by == []
    assert result["b"].checks.overlap is not None
    assert result["a"].status == "ok"  # the judge's status is kept; the filter adds to it


def test_the_overlap_limit_is_exclusive():
    # seven of ten content words are found: exactly 0.7 stays, 0.8 goes
    chunk = "alpha bravo charlie delta echo foxtrot golf"
    at_limit = "alpha bravo charlie delta echo foxtrot golf hotel india juliet"
    over = "alpha bravo charlie delta echo foxtrot golf hotel india"
    items = [labelled("a", at_limit, text=chunk), labelled("b", over, text=chunk)]
    result = run(items, {"a": [1, 0], "b": [0, 1]})
    assert result["a"].checks.overlap == pytest.approx(0.7)
    assert result["a"].checks.rejected_by == []
    assert result["b"].checks.rejected_by == [COPIED]


def test_the_first_of_two_near_duplicates_is_kept():
    items = [labelled("a", Q), labelled("b", Q + " now")]
    result = run(items, {"a": [1.0, 0.0], "b": [1.0, 0.1]})
    assert result["a"].checks.rejected_by == []
    assert result["b"].checks.rejected_by == [NEAR_DUPLICATE]
    assert result["b"].checks.nearest_id == "a"


def test_the_similarity_limit_is_exclusive():
    items = [labelled("a", Q), labelled("b", Q + " x"), labelled("c", Q + " y")]
    at = [0.92, (1 - 0.92**2) ** 0.5]
    over = [0.93, (1 - 0.93**2) ** 0.5]
    result = run(items, {"a": [1.0, 0.0], "b": at, "c": over})
    # b sits exactly on the limit and stays; c is above it
    assert result["b"].checks.rejected_by == []
    assert result["c"].checks.rejected_by == [NEAR_DUPLICATE]


def test_a_question_close_to_a_reference_is_dropped():
    items = [labelled("a", Q)]
    result = run(items, {"a": [1.0, 0.0]}, [Reference("calibration:x", [1.0, 0.0])])
    assert result["a"].checks.rejected_by == [NEAR_DUPLICATE]
    assert result["a"].checks.nearest_id == "calibration:x"


def test_a_rejected_question_does_not_cause_a_later_one_to_be_dropped():
    bad = "too short"
    items = [labelled("a", bad), labelled("b", Q)]
    result = run(items, {"a": [1.0, 0.0], "b": [1.0, 0.0]})
    assert TOO_SHORT in result["a"].checks.rejected_by
    assert result["b"].checks.rejected_by == []


def test_a_question_the_judge_rejected_is_not_a_duplicate_source():
    items = [labelled("a", Q, status="rejected"), labelled("b", Q)]
    result = run(items, {"a": [1.0, 0.0], "b": [1.0, 0.0]})
    assert result["b"].checks.rejected_by == []


def test_handwritten_questions_are_measured_never_rejected_and_block_duplicates():
    copied = "Every change to production needs two approvals before the pipeline may deploy"
    items = [
        labelled("hw-1", copied, source="handwritten"),
        labelled("g-1", copied.replace("Every", "Each")),
    ]
    result = run(items, {"hw-1": [1.0, 0.0], "g-1": [1.0, 0.0]})
    assert result["hw-1"].checks.rejected_by == []
    assert result["hw-1"].checks.overlap == 1.0
    assert result["hw-1"].checks.nearest_id is None  # it is not compared with itself
    assert NEAR_DUPLICATE in result["g-1"].checks.rejected_by
    assert result["g-1"].checks.nearest_id == "hw-1"


def test_the_input_is_not_changed_and_running_twice_gives_the_same_result():
    items = [labelled("a", "too short")]
    first = apply_filters(items, {"a": [1.0]}, [])
    assert items[0].checks == Checks()
    assert apply_filters(first, {"a": [1.0]}, []) == first


def test_no_supporting_text_means_no_overlap_and_no_rejection():
    item = labelled("a", Q).model_copy(update={"support": []})
    assert run([item], {"a": [1.0]})["a"].checks.overlap is None


def job(qtype, behaviour, domains):
    return GenerationJob(
        id=f"{qtype}-01",
        qtype=qtype,
        persona="p",
        doc_ids=(),
        domain=None,
        expected_domains=tuple(domains),
        expected_behaviour=behaviour,
    )


def test_the_balance_report_compares_the_plan_with_what_survived():
    jobs = [
        job("paraphrase", "answer", [Domain.COMPLIANCE]),
        job("paraphrase", "answer", [Domain.COMPLIANCE]),
        job("out_of_scope", "out_of_scope", []),
    ]
    items = [
        labelled("a", Q),
        labelled("b", Q + " again", status="rejected"),
        labelled("hw", Q + " mine", source="handwritten"),
    ]
    report = balance_rows(jobs, items)
    paraphrase = next(r for r in report["type"] if r.name == "paraphrase")
    assert (
        paraphrase.planned,
        paraphrase.written,
        paraphrase.surviving,
        paraphrase.handwritten,
    ) == (2, 2, 1, 1)
    oos = next(r for r in report["type"] if r.name == "out_of_scope")
    assert (oos.planned, oos.written) == (1, 0)
    assert {r.name for r in report["domain"]} == {"compliance"}
    text = render_balance(report)
    assert "by type:" in text
    assert "paraphrase" in text
