"""The provisional dataset: not-rejected items, edits applied, a deterministic split."""

import pytest

from rag_system.errors import ConfigurationError
from rag_system.evaluation.datasets import load_dataset, load_provisional
from rag_system.evaluation.review_sheet import EditBlock, build_sheet, save_sheet
from rag_system.evaluation.runs import RunInfo, RunPaths, save_info, write_rows
from tests.eval_fakes import labelled_item


def write_run(tmp_path, items, decide=None, run_id="rx"):
    paths = RunPaths(run_id, tmp_path)
    write_rows(paths.labelled, items)
    sheet = build_sheet(items, run_id)
    for entry in sheet.items:
        if decide and entry.id in decide:
            decide[entry.id](entry)
    save_sheet(paths.review, sheet)
    save_info(paths, RunInfo(run_id=run_id, created="2026-12-09", question_model="q-model"))
    return paths


def items(n=10):
    return [
        labelled_item(f"item-{k:02d}", f"a different way {k} to ask about topic number {k}")
        for k in range(n)
    ]


def reject(entry):
    entry.decision = "reject"


def test_a_rejected_item_is_left_out_and_pending_ones_are_kept(tmp_path):
    write_run(tmp_path, items(4), {"item-01": reject})
    data = load_provisional("rx", tmp_path)
    assert sorted(i.id for i in data.items) == ["item-00", "item-02", "item-03"]
    assert data.provisional
    assert data.name == "provisional:rx"
    assert data.question_model == "q-model"
    assert any("item-01" in e and "rejected" in e for e in data.excluded)


def test_the_reviewers_edit_wins_over_the_generated_value(tmp_path):
    def edit(entry):
        entry.edit = EditBlock(
            question="a better question than the first one was", key_facts=["new fact"]
        )

    write_run(tmp_path, items(2), {"item-00": edit})
    by_id = {i.id: i for i in load_provisional("rx", tmp_path).items}
    assert by_id["item-00"].question == "a better question than the first one was"
    assert by_id["item-00"].key_facts == ["new fact"]
    assert by_id["item-01"].key_facts == ["two approvals are required"]


def test_an_item_that_is_invalid_as_edited_is_excluded_with_the_reason(tmp_path):
    def break_it(entry):
        entry.edit = EditBlock(expected_behaviour="no_evidence")  # still has supporting chunks

    write_run(tmp_path, items(2), {"item-00": break_it})
    data = load_provisional("rx", tmp_path)
    assert [i.id for i in data.items] == ["item-01"]
    assert any("item-00" in e and "invalid" in e for e in data.excluded)


def test_the_split_is_deterministic_stratified_and_has_both_sides(tmp_path):
    write_run(tmp_path, items(20))
    first = load_provisional("rx", tmp_path)
    again = load_provisional("rx", tmp_path)
    assert [i.split for i in first.items] == [i.split for i in again.items]
    assert first.fingerprint == again.fingerprint
    assert 0 < len(first.split("test")) < len(first.items)
    assert len(first.split("dev")) + len(first.split("test")) == 20
    assert load_provisional("rx", tmp_path, seed=1).fingerprint != first.fingerprint


def test_the_fingerprint_changes_when_a_question_does(tmp_path):
    write_run(tmp_path, items(3))
    before = load_provisional("rx", tmp_path).fingerprint

    def edit(entry):
        entry.edit = EditBlock(question="completely different wording for this one")

    write_run(tmp_path, items(3), {"item-00": edit})
    assert load_provisional("rx", tmp_path).fingerprint != before


def test_the_supporting_chunks_come_from_the_labelled_file(tmp_path):
    write_run(tmp_path, items(1))
    [item] = load_provisional("rx", tmp_path).items
    assert item.supporting[0].chunk_ids == ["c-1"]


def test_a_missing_sheet_and_an_unknown_spec_are_errors(tmp_path):
    with pytest.raises(ConfigurationError, match="does not exist"):
        load_provisional("nope", tmp_path)
    with pytest.raises(ConfigurationError, match="unknown dataset"):
        load_dataset("something", root=tmp_path)
    with pytest.raises(ConfigurationError, match="does not exist"):
        load_dataset("golden-v9", [], datasets_dir=tmp_path)
