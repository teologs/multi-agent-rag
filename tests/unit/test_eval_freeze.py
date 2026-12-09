import json

import pytest

from rag_system.errors import ConfigurationError
from rag_system.evaluation.freeze import (
    FreezeError,
    FreezeInputs,
    assign_splits,
    build_golden,
    code_version,
    corpus_hash,
    dataset_paths,
    load_golden,
    render_counts,
    write_golden,
)
from rag_system.evaluation.review_sheet import EditBlock, build_sheet
from rag_system.evaluation.runs import RunInfo
from rag_system.models import DocumentRecord, Domain
from tests.eval_fakes import labelled_item

ASSIGNMENT = "Which checks apply to the new microservice before launch?"


def record(doc_id="A-1", version=1, content_hash="h1"):
    return DocumentRecord(
        doc_id=doc_id,
        version=version,
        domain=Domain.TECHNICAL,
        title="t",
        content_hash=content_hash,
    )


def entries(n, stratum="paraphrase/answer", forced=()):
    return [(f"k{i:02d}", stratum, f"k{i:02d}" in forced) for i in range(n)]


# --- the split --------------------------------------------------------------------------------


def test_a_split_gives_about_thirty_percent_to_test_in_every_stratum():
    data = entries(10) + entries(10, "conflict/conflict")
    data = [(f"{s}-{k}", s, f) for k, s, f in data]
    result = assign_splits(data, seed=1)
    for stratum in ("paraphrase/answer", "conflict/conflict"):
        members = [k for k, s, _ in data if s == stratum]
        assert sum(result[k] == "test" for k in members) == 3


def test_a_split_is_deterministic_and_ignores_input_order():
    data = entries(20)
    assert assign_splits(data, seed=3) == assign_splits(list(reversed(data)), seed=3)
    assert assign_splits(data, seed=3) != assign_splits(data, seed=4)


def test_a_forced_item_is_in_test_and_counts_toward_the_share():
    data = entries(10, forced={"k00"})
    result = assign_splits(data, seed=1)
    assert result["k00"] == "test"
    assert sum(v == "test" for v in result.values()) == 3  # k00 plus two more


def test_forced_items_beyond_the_share_all_stay_in_test():
    data = entries(4, forced={"k00", "k01", "k02"})
    result = assign_splits(data, seed=1)
    assert [result[f"k0{i}"] for i in range(4)] == ["test", "test", "test", "dev"]


@pytest.mark.parametrize(("size", "test"), [(1, 0), (2, 1), (3, 1), (4, 1), (5, 2)])
def test_small_strata_round_to_the_nearest_whole_item(size, test):
    result = assign_splits(entries(size), seed=1)
    assert sum(v == "test" for v in result.values()) == test


# --- freezing ---------------------------------------------------------------------------------


def inputs(sheet, labelled, **changes):
    fields = {
        "version": "v1",
        "run_id": "r1",
        "seed": 7,
        "sheet": sheet,
        "labelled": labelled,
        "info": RunInfo(
            run_id="r1",
            created="2026-01-01",
            question_model="q-m",
            question_effort="low",
            judge_model="j-m",
            judge_effort="low",
            card_models=["c-m"],
            overrides=["allow_same_judge"],
            prompt_fingerprints={"question": "abc"},
        ),
        "records": [record()],
        "assignment_texts": frozenset(),
        "code_version": "abc1234",
        "created": "2026-02-02",
    }
    return FreezeInputs(**(fields | changes))


def decided(labelled, decisions):
    sheet = build_sheet(labelled, "r1")
    sheet.items = [i.model_copy(update={"decision": decisions[i.id]}) for i in sheet.items]
    return sheet


def test_freezing_merges_accepted_items_assigns_ids_and_splits():
    labelled = [labelled_item(f"i{n}") for n in range(10)]
    sheet = decided(labelled, {f"i{n}": "accept" if n < 8 else "reject" for n in range(10)})
    items, manifest = build_golden(inputs(sheet, labelled))
    assert [i.id for i in items] == [f"g1-{n:04d}" for n in range(1, 9)]
    assert {i.split for i in items} == {"dev", "test"}
    assert items[0].supporting[0].sections == ["Rule"]
    assert items[0].overlap == 0.25
    assert manifest.items == 8
    assert manifest.acceptance.model_dump() == {
        "reviewed": 10,
        "accepted": 8,
        "rejected": 2,
        "edited": 0,
    }
    assert manifest.models == {"cards": "c-m", "questions": "q-m", "judge": "j-m"}
    assert manifest.overrides == ["allow_same_judge"]
    assert manifest.prompt_fingerprints == {"question": "abc"}
    assert manifest.corpus_hash == corpus_hash([record()])
    assert manifest.counts == {
        "paraphrase/answer": {
            "dev": sum(i.split == "dev" for i in items),
            "test": sum(i.split == "test" for i in items),
        }
    }


def test_the_assignment_questions_always_go_to_test():
    labelled = [labelled_item(f"i{n}") for n in range(9)]
    labelled.append(labelled_item("assign", ASSIGNMENT))
    sheet = decided(labelled, {i.id: "accept" for i in labelled})
    items, _ = build_golden(
        inputs(sheet, labelled, assignment_texts=frozenset({ASSIGNMENT.casefold()}))
    )
    assert next(i for i in items if i.question == ASSIGNMENT).split == "test"


def test_pending_items_block_the_freeze():
    labelled = [labelled_item("a"), labelled_item("b")]
    sheet = decided(labelled, {"a": "accept", "b": "pending"})
    with pytest.raises(FreezeError, match="1 items are still pending"):
        build_golden(inputs(sheet, labelled))


def test_nothing_accepted_cannot_be_frozen():
    labelled = [labelled_item("a")]
    with pytest.raises(FreezeError, match="no item was accepted"):
        build_golden(inputs(decided(labelled, {"a": "reject"}), labelled))


def test_edits_are_applied_and_counted():
    labelled = [labelled_item("a")]
    sheet = decided(labelled, {"a": "accept"})
    sheet.items[0] = sheet.items[0].model_copy(
        update={"edit": EditBlock(question="A reviewed question?", persona="auditor")}
    )
    items, manifest = build_golden(inputs(sheet, labelled))
    assert items[0].question == "A reviewed question?"
    assert items[0].persona == "auditor"
    assert manifest.acceptance.edited == 1


def test_an_item_that_became_invalid_names_the_problem():
    labelled = [labelled_item("a")]
    sheet = decided(labelled, {"a": "accept"})
    sheet.items[0] = sheet.items[0].model_copy(update={"edit": EditBlock(expected_domains=[])})
    with pytest.raises(FreezeError, match="invalid items: a"):
        build_golden(inputs(sheet, labelled))


def test_an_edit_to_a_behaviour_without_evidence_drops_the_supporting_chunks():
    labelled = [labelled_item("a")]
    sheet = decided(labelled, {"a": "accept"})
    sheet.items[0] = sheet.items[0].model_copy(
        update={
            "edit": EditBlock(qtype="unanswerable", expected_behaviour="no_evidence", key_facts=[])
        }
    )
    items, _ = build_golden(inputs(sheet, labelled))
    assert items[0].supporting == []


def test_a_sheet_item_missing_from_the_labelled_file_is_an_error():
    labelled = [labelled_item("a")]
    sheet = decided(labelled, {"a": "accept"})
    with pytest.raises(FreezeError, match="not in the labelled file"):
        build_golden(inputs(sheet, []))


# --- files and loading ------------------------------------------------------------------------


def frozen(tmp_path):
    labelled = [labelled_item(f"i{n}") for n in range(4)]
    items, manifest = build_golden(
        inputs(decided(labelled, {i.id: "accept" for i in labelled}), labelled)
    )
    write_golden(items, manifest, tmp_path)
    return items, manifest


def test_the_files_are_written_and_load_back(tmp_path):
    items, manifest = frozen(tmp_path)
    items_path, manifest_path = dataset_paths("v1", tmp_path)
    assert len(items_path.read_text(encoding="utf-8").splitlines()) == 4
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["version"] == "v1"
    loaded = load_golden("v1", [record()], tmp_path)
    assert loaded.items == items
    assert loaded.manifest == manifest
    assert not loaded.corpus_changed
    assert len(loaded.split("dev")) + len(loaded.split("test")) == 4


def test_an_existing_version_is_never_overwritten(tmp_path):
    items, manifest = frozen(tmp_path)
    before = dataset_paths("v1", tmp_path)[0].read_text(encoding="utf-8")
    with pytest.raises(FreezeError, match="never overwritten"):
        write_golden(items[:1], manifest, tmp_path)
    assert dataset_paths("v1", tmp_path)[0].read_text(encoding="utf-8") == before


def test_a_changed_corpus_is_warned_about_on_loading(tmp_path):
    frozen(tmp_path)
    warnings: list[str] = []
    loaded = load_golden("v1", [record(content_hash="changed")], tmp_path, warn=warnings.append)
    assert loaded.corpus_changed
    assert "answer keys may be out of date" in warnings[0]
    quiet: list[str] = []
    load_golden("v1", [record()], tmp_path, warn=quiet.append)
    assert quiet == []


def test_a_new_version_is_a_new_file(tmp_path):
    items, manifest = frozen(tmp_path)
    write_golden(items, manifest.model_copy(update={"version": "v2"}), tmp_path)
    assert dataset_paths("v2", tmp_path)[0].is_file()


@pytest.mark.parametrize("version", ["1", "v", "latest", "v1/../x", ""])
def test_a_version_must_look_like_v_and_a_number(version, tmp_path):
    with pytest.raises(ConfigurationError):
        dataset_paths(version, tmp_path)


def test_a_missing_version_is_a_configuration_error(tmp_path):
    with pytest.raises(ConfigurationError, match="does not exist"):
        load_golden("v9", [], tmp_path)


def test_the_corpus_hash_depends_on_version_and_content_but_not_order():
    a, b = record("A-1"), record("B-1", content_hash="h2")
    assert corpus_hash([a, b]) == corpus_hash([b, a])
    assert corpus_hash([a, b]) != corpus_hash([a])
    assert corpus_hash([a]) != corpus_hash([record(version=2)])
    assert corpus_hash([a]) != corpus_hash([record(content_hash="other")])


def test_the_code_version_is_a_commit_or_unknown(tmp_path):
    assert code_version(tmp_path) == "unknown"  # not a repository
    assert code_version()  # this repository


def test_the_counts_are_summarised_per_type():
    labelled = [labelled_item(f"i{n}") for n in range(4)]
    items, _ = build_golden(inputs(decided(labelled, {i.id: "accept" for i in labelled}), labelled))
    text = render_counts(items)
    assert text.startswith("4 items:")
    assert "paraphrase" in text


def test_the_origin_is_carried_into_the_golden_item():
    example = labelled_item("h1")
    example.candidate.source = "handwritten"
    example.candidate.origin = "existing_probe"
    labelled = [example, labelled_item("g1")]
    sheet = decided(labelled, {"h1": "accept", "g1": "accept"})
    items, _ = build_golden(inputs(sheet, labelled))
    assert sorted((i.source, i.origin) for i in items) == [
        ("generated", None),
        ("handwritten", "existing_probe"),
    ]
