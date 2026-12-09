import pytest
from pydantic import ValidationError

from rag_system.evaluation.dataset import CardStore, DocCard, build_overview
from rag_system.models import DocumentRecord, Domain
from tests.eval_fakes import ABSTRACT


def card(**changes):
    fields = {
        "doc_id": "TECH-DEP-001",
        "version": 2,
        "content_hash": "abc",
        "domain": "technical",
        "title": "Deployment",
        "abstract": ABSTRACT,
        "topics": ["deployment", "rollback", "approvals"],
        "entities": ["rollctl"],
        "audience": "engineers",
        "card_model": "m",
    }
    return DocCard.model_validate(fields | changes)


def test_a_valid_card_has_no_flags_by_default():
    assert card().flags == []


@pytest.mark.parametrize(
    "changes",
    [
        {"topics": ["a", "b"]},  # too few
        {"topics": [f"t{i}" for i in range(9)]},  # too many
        {"abstract": "Too short."},
        {"abstract": " ".join(["word"] * 91)},
        {"abstract": "   "},
        {"topics": ["a", "", "c"]},
        {"topics": ["a", "  ", "c"]},
        {"entities": [""]},
        {"title": ""},
        {"audience": " "},
        {"card_model": ""},
        {"version": 0},
        {"domain": "finance"},
    ],
)
def test_invalid_cards_are_rejected(changes):
    with pytest.raises(ValidationError):
        card(**changes)


@pytest.mark.parametrize("words", [20, 90])
def test_abstract_length_boundaries_are_inclusive(words):
    assert card(abstract=" ".join(["word"] * words))


def test_topic_count_boundaries_are_inclusive():
    assert card(topics=["a", "b", "c"])
    assert card(topics=[f"t{i}" for i in range(8)])


def test_entities_may_be_empty_and_text_is_trimmed():
    c = card(entities=[], title="  Padded  ")
    assert c.entities == []
    assert c.title == "Padded"


def record(**changes):
    fields = {"doc_id": "TECH-DEP-001", "version": 2, "domain": "technical", "title": "t",
              "content_hash": "abc"}  # fmt: skip
    return DocumentRecord.model_validate(fields | changes)


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, True),
        ({"version": 3}, False),
        ({"content_hash": "other"}, False),
        ({"domain": "business"}, False),
        ({"doc_id": "TECH-DEP-002"}, False),
    ],
)
def test_a_card_describes_only_its_own_version(changes, expected):
    assert card().describes(record(**changes)) is expected


def test_the_overview_is_sorted_and_stable():
    a = card(doc_id="TECH-A-001", title="beta page", topics=["zeta", "Alpha", "mid"])
    b = card(doc_id="TECH-B-001", title="Alpha page")
    c = card(doc_id="BIZ-A-001", domain="business", title="Budget")
    first = build_overview([a, b, c])
    assert first == build_overview([c, b, a])
    assert [e.title for e in first.domains[Domain.TECHNICAL]] == ["Alpha page", "beta page"]
    assert first.domains[Domain.TECHNICAL][1].topics == ["Alpha", "mid", "zeta"]
    assert first.domains[Domain.COMPLIANCE] == []
    assert set(first.model_dump()["domains"]) == set(Domain)


def test_the_overview_has_no_wording_beyond_titles_and_topics():
    dumped = build_overview([card()]).model_dump_json()
    assert ABSTRACT not in dumped
    assert "rollctl" not in dumped


def test_store_round_trip_and_invalid_files(tmp_path, caplog):
    store = CardStore(tmp_path)
    assert store.load("TECH-DEP-001") is None
    store.save(card())
    assert store.load("TECH-DEP-001") == card()
    (tmp_path / "BAD-DOC-001.json").write_text("{}", encoding="utf-8")
    store.save_overview(build_overview([card()]))
    assert set(store.load_all()) == {"TECH-DEP-001"}  # neither the bad file nor the overview
    assert store.overview_text() is not None
    assert "not a valid card" in caplog.text
