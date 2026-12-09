import pytest
from pydantic import ValidationError

from rag_system.evaluation.golden import Acceptance, GoldenItem, SupportRef


def item(**changes):
    fields = {
        "id": "g1-0001",
        "question": "How many approvals does a production change need?",
        "qtype": "paraphrase",
        "persona": "engineer",
        "expected_domains": ["compliance"],
        "expected_behaviour": "answer",
        "supporting": [SupportRef(doc_id="SEC-POL-009", version=1, chunk_ids=["c1"])],
        "key_facts": ["two approvals"],
        "overlap": 0.3,
        "source": "generated",
        "split": "dev",
    }
    return GoldenItem.model_validate(fields | changes)


def test_a_valid_item_is_accepted():
    assert item().expected_behaviour == "answer"


@pytest.mark.parametrize(
    "changes",
    [
        {"key_facts": []},  # an answer needs key facts
        {"key_facts": ["fine", " "]},
        {"supporting": []},  # an answer needs supporting chunks
        {"expected_domains": []},  # only out_of_scope has no domain
        {"expected_winner_doc_id": "SEC-POL-009"},  # only a conflict has a winner
        {"overlap": 1.2},
        {"overlap": -0.1},
        {"question": "  "},
        {"persona": ""},
        {"qtype": "trivia"},
        {"split": "train"},
        {"qtype": "conflict"},  # a conflict question must have the behaviour conflict
        {"qtype": "unanswerable"},  # ... and unanswerable needs no_evidence
        {"qtype": "out_of_scope"},
    ],
)
def test_invalid_items_are_rejected(changes):
    with pytest.raises(ValidationError):
        item(**changes)


def test_a_no_evidence_item_has_no_key_facts_or_support():
    ok = item(qtype="unanswerable", expected_behaviour="no_evidence", key_facts=[], supporting=[])
    assert ok.supporting == []
    with pytest.raises(ValidationError):  # support makes no sense when nothing answers it
        item(qtype="unanswerable", expected_behaviour="no_evidence", key_facts=[])


def test_an_out_of_scope_item_has_no_domain():
    ok = item(
        qtype="out_of_scope",
        expected_behaviour="out_of_scope",
        expected_domains=[],
        key_facts=[],
        supporting=[],
    )
    assert ok.expected_domains == []
    with pytest.raises(ValidationError):  # out_of_scope behaviour needs the type, too
        item(expected_behaviour="out_of_scope", expected_domains=[], key_facts=[], supporting=[])


def test_a_conflict_item_may_name_a_winner_or_none():
    assert item(qtype="conflict", expected_behaviour="conflict").expected_winner_doc_id is None
    named = item(
        qtype="conflict", expected_behaviour="conflict", expected_winner_doc_id="SEC-POL-009"
    )
    assert named.expected_winner_doc_id == "SEC-POL-009"


def test_a_negation_question_can_have_the_conflict_behaviour():
    assert item(qtype="negation", expected_behaviour="conflict").qtype == "negation"


def test_text_fields_are_trimmed():
    assert item(question="  Why?  ").question == "Why?"


def test_the_acceptance_rate():
    assert Acceptance(reviewed=4, accepted=3, rejected=1, edited=1).rate == 0.75
    assert Acceptance(reviewed=0, accepted=0, rejected=0, edited=0).rate == 0.0
