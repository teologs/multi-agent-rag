import pytest

from rag_system.errors import ConfigurationError
from rag_system.evaluation.handwritten import (
    all_handwritten,
    assignment_questions,
    describe_origins,
    handwritten_id,
    load_assignment_questions,
    load_handwritten,
    load_probe_questions,
    normalize_question,
)

FILE = """\
questions:
  - origin: existing_probe
    qtype: exact_id
    question: "What does ERR-5021 mean?"
    persona: "on-call engineer"
    expected_domains: [technical]
    expected_behaviour: answer
    expected_doc_ids: [TECH-API-002]
    key_facts: []
  - origin: mine
    qtype: exact_id
    question: ""
    persona: ""
    expected_domains: []
    expected_behaviour: answer
  - origin: mine
    qtype: conflict
    question: "  Does a purchase of 8,000 EUR need the Finance Director? "
    expected_domains: [business]
    expected_behaviour: conflict
    expected_doc_ids: [BIZ-APPR-001, BIZ-MEMO-001]
    expected_winner_doc_id: BIZ-APPR-001
    key_facts: ["the matrix wins"]
"""


def write(tmp_path, text=FILE):
    path = tmp_path / "handwritten.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_empty_slots_are_skipped_and_filled_ones_become_candidates(tmp_path):
    items = load_handwritten(write(tmp_path))
    assert [i.qtype for i in items] == ["exact_id", "conflict"]
    first, second = items
    assert first.source == "handwritten"
    assert first.source_doc_ids == ["TECH-API-002"]
    assert second.question == "Does a purchase of 8,000 EUR need the Finance Director?"
    assert second.persona == "employee"  # an empty persona gets a default
    assert second.expected_winner_doc_id == "BIZ-APPR-001"
    assert second.key_facts == ["the matrix wins"]
    assert [i.origin for i in items] == ["existing_probe", "mine"]


def test_ids_are_stable_and_ignore_case_and_spacing():
    assert handwritten_id("What does  ERR-5021 mean?") == handwritten_id(
        "what does err-5021 mean? "
    )
    assert handwritten_id("a b") != handwritten_id("a c")
    assert normalize_question(" A  B ") == "a b"


def test_a_question_written_twice_is_used_once(tmp_path):
    twice = FILE + FILE.split("questions:\n")[1].split("  - origin: mine", maxsplit=1)[0]
    assert len(load_handwritten(write(tmp_path, twice))) == 2


def test_a_missing_file_gives_no_questions(tmp_path):
    assert load_handwritten(tmp_path / "none.yaml") == []


@pytest.mark.parametrize(
    "text",
    ["questions: [{qtype: poetry, question: x}]", "questions: [{question: x}]", "- not a mapping"],
)
def test_an_invalid_file_is_a_configuration_error(tmp_path, text):
    with pytest.raises(ConfigurationError):
        load_handwritten(write(tmp_path, text))


def test_the_real_file_loads_with_its_examples_and_empty_slots():
    items = load_handwritten()
    assert items
    assert all(i.question for i in items)
    assert len({i.id for i in items}) == len(items)


def test_the_assignment_questions_come_from_the_routing_probes():
    questions = load_assignment_questions()
    assert len(questions) == 3
    assert {q.source for q in questions} == {"handwritten"}
    assert {q.origin for q in questions} == {"assignment"}
    assert len(assignment_questions()) == 3
    assert any("microservice" in q.question for q in questions)


def test_assignment_questions_already_in_the_file_are_not_added_twice(tmp_path):
    own = load_assignment_questions()[0]
    text = f"""questions:
  - qtype: procedural
    question: "{own.question}"
    expected_domains: [technical]
"""
    merged = all_handwritten(write(tmp_path, text))
    assert len(merged) == 3
    assert merged[0].qtype == "procedural"  # the person's own entry wins


def test_the_probe_questions_are_listed_with_their_origin():
    questions = load_probe_questions()
    assert questions["calibration:cal-gateway-timeout"] == "What does ERR-5021 mean?"
    assert len(questions) > 40


def test_an_entry_without_an_origin_is_the_persons_own(tmp_path):
    text = "questions:\n  - qtype: paraphrase\n    question: x y z w\n"
    assert load_handwritten(write(tmp_path, text))[0].origin == "mine"


def test_an_unknown_origin_is_a_configuration_error(tmp_path):
    text = "questions: [{origin: friend, qtype: paraphrase, question: x}]"
    with pytest.raises(ConfigurationError):
        load_handwritten(write(tmp_path, text))


def test_the_real_file_keeps_its_examples_apart_from_the_empty_slots():
    origins = [i.origin for i in load_handwritten()]
    assert origins
    assert "existing_probe" in origins
    assert "mine" not in origins  # every slot of the person is still empty


def test_origins_are_described_one_by_one():
    assert describe_origins([]) == "none"
    assert describe_origins([None, None]) == "none"
    text = describe_origins(["existing_probe", "mine", "existing_probe", "assignment", None])
    assert text == "1 your own, 2 copied from the probe examples, 1 from the assignment"
