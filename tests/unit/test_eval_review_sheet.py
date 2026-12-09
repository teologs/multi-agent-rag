import pytest
import yaml

from rag_system.errors import ConfigurationError
from rag_system.evaluation.review_sheet import (
    EditBlock,
    Sheet,
    build_sheet,
    interactive_review,
    load_sheet,
    render_item,
    save_sheet,
    sheet_text,
)
from tests.eval_fakes import labelled_item


def items():
    return [
        labelled_item("a"),
        labelled_item("b", status="needs_review", reasons=["the writer expected X"]),
        labelled_item("c", status="rejected", reasons=["ambiguous"]),
    ]


def test_rejected_items_are_listed_apart_and_the_rest_start_pending():
    sheet = build_sheet(items(), "r1")
    assert [i.id for i in sheet.items] == ["a", "b"]
    assert {i.decision for i in sheet.items} == {"pending"}
    assert sheet.items[1].status == "needs_review"
    assert sheet.items[1].why_review == ["the writer expected X"]
    assert [(r.id, r.reasons) for r in sheet.auto_rejected] == [("c", ["ambiguous"])]


def test_a_filter_rejection_is_listed_with_its_filter_name():
    item = labelled_item("d")
    item = item.model_copy(
        update={"checks": item.checks.model_copy(update={"rejected_by": ["copied_wording"]})}
    )
    sheet = build_sheet([item], "r1")
    assert sheet.items == []
    assert sheet.auto_rejected[0].reasons == ["filter: copied_wording"]


def test_the_sheet_shows_the_evidence_the_metrics_and_the_judge_note():
    item = build_sheet(items(), "r1").items[0]
    assert item.supporting[0].section == "Rule"
    assert item.supporting[0].excerpt == "Two approvals are required."
    assert item.metrics["overlap"] == 0.25
    assert item.judge_notes == "a note"
    assert item.writer_expected_behaviour is None


def test_a_sheet_survives_a_write_and_read(tmp_path):
    sheet = build_sheet(items(), "r1")
    path = tmp_path / "review" / "r1.yaml"
    save_sheet(path, sheet)
    assert load_sheet(path) == sheet
    assert sheet_text(sheet).startswith("# Review sheet")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert raw["items"][0]["decision"] == "pending"
    assert raw["items"][0]["edit"] == {}


def test_a_missing_or_damaged_file_is_handled(tmp_path):
    assert load_sheet(tmp_path / "none.yaml") is None
    bad = tmp_path / "bad.yaml"
    bad.write_text("items: [{id: x}]", encoding="utf-8")
    with pytest.raises(ConfigurationError, match=r"bad\.yaml"):
        load_sheet(bad)


def test_rebuilding_keeps_decisions_and_edits_of_unchanged_items():
    first = build_sheet(items(), "r1")
    first.items[0] = first.items[0].model_copy(
        update={"decision": "accept", "edit": EditBlock(question="Better?"), "note": "ok"}
    )
    again = build_sheet(items(), "r1", first)
    assert again.items[0].decision == "accept"
    assert again.items[0].effective()["question"] == "Better?"
    assert again.items[0].note == "ok"
    assert again.items[1].decision == "pending"


def test_an_item_that_changed_since_review_is_pending_again():
    first = build_sheet(items(), "r1")
    first.items[0] = first.items[0].model_copy(update={"decision": "accept"})
    changed = [labelled_item("a", key_facts=["a different fact"]), *items()[1:]]
    assert build_sheet(changed, "r1", first).items[0].decision == "pending"


def test_an_edit_block_only_allows_known_fields_and_overrides_only_what_it_names():
    with pytest.raises(ValueError):  # noqa: PT011
        EditBlock.model_validate({"decision": "accept"})
    item = build_sheet(items(), "r1").items[0]
    edited = item.model_copy(
        update={"edit": EditBlock(key_facts=["x"], expected_winner_doc_id=None)}
    )
    fields = edited.effective()
    assert fields["key_facts"] == ["x"]
    assert fields["question"] == item.question
    assert "expected_winner_doc_id" in edited.edit.model_fields_set


def test_problems_say_why_an_edited_item_could_not_be_frozen():
    item = build_sheet(items(), "r1").items[0]
    assert item.problems() == []
    bad = item.model_copy(update={"edit": EditBlock(expected_behaviour="no_evidence")})
    assert any(
        "no_evidence" in p or "supporting" in p or "unanswerable" in p for p in bad.problems()
    )
    empty = item.model_copy(update={"edit": EditBlock(key_facts=[])})
    assert any("key_facts" in p for p in empty.problems())


def test_the_acceptance_counts_decisions_and_edits():
    sheet = build_sheet(items(), "r1")
    sheet.items[0] = sheet.items[0].model_copy(
        update={"decision": "accept", "edit": EditBlock(question="Edited?")}
    )
    sheet.items[1] = sheet.items[1].model_copy(update={"decision": "reject"})
    acceptance = sheet.acceptance()
    assert (acceptance.reviewed, acceptance.accepted, acceptance.rejected, acceptance.edited) == (
        2,
        1,
        1,
        1,
    )
    assert sheet.counts() == {"pending": 0, "accept": 1, "reject": 1}


# --- the interactive walk-through ---------------------------------------------------------------


def session(tmp_path, keys, editor=lambda text: text):
    path = tmp_path / "r1.yaml"
    if not path.exists():
        save_sheet(path, build_sheet(items(), "r1"))
    answers = iter(keys)
    shown: list[str] = []
    progress = interactive_review(
        path, ask=lambda prompt: next(answers), say=shown.append, editor=editor
    )
    return progress, load_sheet(path), shown


def test_accept_and_reject_are_saved_after_each_item(tmp_path):
    progress, sheet, _ = session(tmp_path, ["a", "r"])
    assert (progress.accepted, progress.rejected) == (1, 1)
    assert [i.decision for i in sheet.items] == ["accept", "reject"]


def test_quitting_keeps_what_was_decided_and_the_next_session_resumes(tmp_path):
    progress, sheet, _ = session(tmp_path, ["a", "q"])
    assert progress.quit_early
    assert [i.decision for i in sheet.items] == ["accept", "pending"]
    progress, sheet, shown = session(tmp_path, ["r"])
    assert [i.decision for i in sheet.items] == ["accept", "reject"]
    assert "1 of 1" in shown[0]  # only the pending one is shown


def test_skip_leaves_the_item_pending(tmp_path):
    progress, sheet, _ = session(tmp_path, ["s", "s"])
    assert progress.skipped == 2
    assert {i.decision for i in sheet.items} == {"pending"}


def test_an_unknown_key_shows_the_help_and_asks_again(tmp_path):
    _, sheet, shown = session(tmp_path, ["?", "a", "a"])
    assert any("a accept" in line for line in shown)
    assert sheet.items[0].decision == "accept"


def test_an_item_that_cannot_be_frozen_cannot_be_accepted(tmp_path):
    path = tmp_path / "r1.yaml"
    sheet = build_sheet(items(), "r1")
    sheet.items[0] = sheet.items[0].model_copy(update={"edit": EditBlock(key_facts=[])})
    save_sheet(path, sheet)
    _, after, shown = session(tmp_path, ["a", "r", "r"])
    assert any("cannot accept yet" in line for line in shown)
    assert after.items[0].decision == "reject"


def test_the_editor_changes_are_stored_as_an_edit_block(tmp_path):
    def editor(text):
        data = yaml.safe_load(text)
        assert data["question"].startswith("how does")
        data["question"] = "A better question about approvals?"
        data["key_facts"] = ["fact one", "fact two"]
        return yaml.safe_dump(data)

    _, sheet, _ = session(tmp_path, ["e", "a", "q"], editor)
    first = sheet.items[0]
    assert first.decision == "accept"
    assert first.edit.model_dump(exclude_unset=True) == {
        "question": "A better question about approvals?",
        "key_facts": ["fact one", "fact two"],
    }
    assert first.question.startswith("how does")  # the generated text is kept for comparison


def test_a_broken_edit_is_not_saved_and_the_item_stays_open(tmp_path):
    _, sheet, shown = session(tmp_path, ["e", "q"], lambda text: "qtype: [unclosed")
    assert any("not saved" in line for line in shown)
    assert sheet.items[0].edit.model_fields_set == set()
    _, sheet, shown = session(tmp_path, ["e", "q"], lambda text: "qtype: poetry")
    assert any("not saved" in line for line in shown)
    _, sheet, shown = session(tmp_path, ["e", "q"], lambda text: "- a list")
    assert any("not saved" in line for line in shown)


def test_the_review_needs_a_sheet(tmp_path):
    with pytest.raises(ConfigurationError, match="run `review` first"):
        interactive_review(tmp_path / "none.yaml", ask=lambda p: "q", say=lambda s: None)


def test_an_item_is_shown_with_its_warnings_and_evidence():
    item = build_sheet(items(), "r1").items[1]
    text = render_item(item, "2 of 2")
    assert "CHECK THIS" in text
    assert "the writer expected X" in text
    assert "CMP-A-001 / Rule" in text
    assert "key facts" in text


def test_the_sheet_model_rejects_an_unknown_decision():
    with pytest.raises(ValueError):  # noqa: PT011
        Sheet.model_validate(
            {
                "run_id": "r",
                "items": [{**build_sheet(items(), "r").items[0].model_dump(), "decision": "maybe"}],
            }
        )


def test_the_origin_of_a_hand_written_question_reaches_the_sheet_and_survives_a_write(tmp_path):
    example = labelled_item("h1")
    example.candidate.source = "handwritten"
    example.candidate.origin = "existing_probe"
    sheet = build_sheet([example, labelled_item("g1")], "r1")
    assert [(i.source, i.origin) for i in sheet.items] == [
        ("handwritten", "existing_probe"),
        ("generated", None),
    ]
    path = tmp_path / "sheet.yaml"
    save_sheet(path, sheet)
    loaded = load_sheet(path)
    assert loaded is not None
    assert [i.origin for i in loaded.items] == ["existing_probe", None]
    assert load_sheet(path) == sheet
