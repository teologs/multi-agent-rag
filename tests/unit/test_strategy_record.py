"""The demo questions, the checks of a cell and how a re-run is merged into the record."""

import json
import re
from pathlib import Path
from typing import get_args

import pytest
import yaml
from pydantic import ValidationError

from rag_system.errors import ConfigurationError
from rag_system.evaluation.golden import BEHAVIOURS
from rag_system.models import Domain
from rag_system.pipeline import PRESETS
from rag_system.strategy_record import (
    DEFAULT_PRESETS,
    QUESTIONS_FILE,
    Behaviour,
    Cell,
    ConflictView,
    error_cell,
    load_questions,
    load_record,
    merge_cells,
    observed_behaviour,
    summarize_preset,
)
from tests.strategy_fakes import (
    make_cell,
    make_conflict,
    make_demo_response,
    make_meta,
    make_question,
    make_record,
)

ROOT = Path(__file__).resolve().parents[2]
CATEGORIES = [
    "multi_domain",
    "exact_id",
    "vague",
    "cross_domain_rule",
    "conflict",
    "unanswerable",
    "out_of_scope",
    "false_premise",
]


# ---- the question file ------------------------------------------------------------------------


def test_the_demo_has_one_question_per_category_with_unique_ids():
    questions = load_questions()
    assert [q.category for q in questions] == CATEGORIES
    assert len({q.id for q in questions}) == len(questions)


def test_the_demo_behaviours_are_the_behaviours_of_the_evaluation():
    assert set(get_args(Behaviour)) == set(BEHAVIOURS)


def test_the_default_presets_are_ten_known_presets():
    assert len(DEFAULT_PRESETS) == 10
    assert set(DEFAULT_PRESETS) <= set(PRESETS)


def document_domains() -> dict[str, str]:
    """Document id -> domain, read from the front matter of every file of ``data/``."""
    found = {}
    for path in (ROOT / "data").glob("*/*.md"):
        meta = re.search(r"^doc_id: (\S+)\n.*?^domain: (\w+)", path.read_text(), re.M | re.S)
        assert meta, path
        found[meta.group(1)] = meta.group(2)
    return found


def test_every_expected_document_exists_and_belongs_to_an_expected_domain():
    documents = document_domains()
    for q in load_questions():
        for doc_id in q.expected_doc_ids:
            assert doc_id in documents, f"{q.id}: no document {doc_id}"
            assert Domain(documents[doc_id]) in q.expected_domains, f"{q.id}: {doc_id}"


def labelled_sources() -> list[tuple[str, str, dict[str, object]]]:
    """(source, question, labels) of every existing labelled question the demo may come from."""
    found: list[tuple[str, str, dict[str, object]]] = []
    for name in ("routing", "calibration"):
        for item in yaml.safe_load((ROOT / "data" / "probes" / f"{name}.yaml").read_text()):
            labels: dict[str, object] = {}
            if "expected" in item:
                labels["domains"] = sorted(item["expected"])
            if item.get("label") in ("answerable", "unanswerable", "conflict"):
                labels["behaviour"] = {
                    "answerable": "answer",
                    "unanswerable": "no_evidence",
                    "conflict": "conflict",
                }[item["label"]]
            if "expected_doc_ids" in item:
                labels["docs"] = sorted(item["expected_doc_ids"])
            if "expected_winner_doc_id" in item:
                labels["winner"] = item["expected_winner_doc_id"]
            found.append((f"{name}:{item['id']}", item["question"], labels))
    for line in (ROOT / "eval" / "labelled" / "r2.jsonl").read_text().splitlines():
        candidate = json.loads(line)["candidate"]
        found.append(
            (
                f"r2:{candidate['id']}",
                candidate["question"],
                {
                    "domains": sorted(candidate["expected_domains"]),
                    "behaviour": candidate["expected_behaviour"],
                },
            )
        )
    return found


def test_every_demo_question_and_its_labels_come_from_existing_labelled_material():
    sources = labelled_sources()
    for q in load_questions():
        matches = [(s, labels) for s, text, labels in sources if text == q.question]
        assert matches, f"{q.id}: the question is in none of the labelled files"
        for source, labels in matches:
            where = f"{q.id} against {source}"
            if "domains" in labels:
                assert labels["domains"] == sorted(d.value for d in q.expected_domains), where
            if "behaviour" in labels:
                assert labels["behaviour"] == q.expected_behaviour, where
            if "winner" in labels:
                assert labels["winner"] == q.expected_winner_doc_id, where


def test_a_question_file_that_cannot_be_read_is_a_configuration_error(tmp_path):
    for text in ("questions: [{id: x}]", "not: a list", ": ["):
        bad = tmp_path / "q.yaml"
        bad.write_text(text)
        with pytest.raises(ConfigurationError, match="cannot read the demo questions"):
            load_questions(bad)
    with pytest.raises(ConfigurationError, match="cannot read"):
        load_questions(tmp_path / "missing.yaml")


def test_a_question_id_that_appears_twice_is_refused(tmp_path):
    source = yaml.safe_load(QUESTIONS_FILE.read_text())
    source["questions"].append(source["questions"][0])
    path = tmp_path / "q.yaml"
    path.write_text(yaml.safe_dump(source))
    with pytest.raises(ConfigurationError, match="appears twice"):
        load_questions(path)


@pytest.mark.parametrize(
    "changes",
    [
        {"expected_behaviour": "out_of_scope"},  # domains must then be empty
        {"expected_domains": []},  # empty domains only for out of scope
        {"expected_winner_doc_id": "TECH-1"},  # a winner only for a conflict
        {"expected_behaviour": "conflict", "expected_winner_doc_id": "OTHER"},  # not a cited doc
        {"expected_behaviour": "no_evidence"},  # no evidence, yet a document is expected
    ],
)
def test_contradicting_labels_are_refused(changes):
    with pytest.raises(ValidationError):
        make_question(**changes)


# ---- what the system did ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (make_demo_response(in_scope=False, domains=(), level=None, cited=()), "out_of_scope"),
        (make_demo_response(), "answer"),
        (make_demo_response(level="medium"), "answer"),
        (make_demo_response(level="low"), "no_evidence"),
        (make_demo_response(status="no_evidence", level="low", cited=()), "no_evidence"),
        (make_demo_response(status="error", level=None, cited=()), "no_evidence"),
        (make_demo_response(conflicts=[make_conflict()], cited=("A", "B")), "conflict"),
    ],
    ids=["refused", "high", "medium", "low", "no evidence", "failed agent", "conflict"],
)
def test_the_observed_behaviour(response, expected):
    assert observed_behaviour(response) == expected


# ---- a cell -----------------------------------------------------------------------------------


def test_a_cell_keeps_what_the_notebook_shows():
    response = make_demo_response(
        domains=("compliance", "technical"),
        cited=("TECH-1", "SEC-1"),
        queries=("how do i", "rewritten", "imagined passage"),
        transform="hypothetical passage",
        models={"gpt-5.4-nano-2026": 3, "gpt-5.4-mini-2026": 1},
        tokens=(1000, 200),
        escalation=True,
    )
    cell = make_cell(make_question(expected_domains=["technical", "compliance"]), "hyde", response)
    assert (cell.preset, cell.question_id, cell.status) == ("hyde", "q1", "ok")
    assert cell.behaviour == "answer"
    assert cell.routed == ["compliance", "technical"]
    assert cell.cited_doc_ids == ["SEC-1", "TECH-1"]
    assert (cell.confidence_level, cell.confidence_score) == ("high", 0.8)
    assert (cell.conflict_status, cell.escalation_required) == ("ok", True)
    assert (cell.calls, cell.latency_ms, cell.cost_usd) == (4, 1500, 0.002)
    assert (cell.input_tokens, cell.output_tokens) == (2000, 400)
    technical = cell.domain("technical")
    assert technical is not None
    assert technical.queries == ["how do i", "rewritten", "imagined passage"]
    assert technical.transform == "hypothetical passage"
    assert (technical.retrieved, technical.kept) == (2, 1)
    assert [(h.doc_id, h.kept) for h in technical.top] == [("TECH-1", True), ("TECH-2", False)]
    assert cell.domain("business") is None


def test_a_cell_keeps_how_the_retry_searched_and_what_it_did_not_grade_again():
    response = make_demo_response(
        queries=("how do i", "retry rewrite"),
        transform="retry: rewrote into 1 query",
        retry="rewrite",
        skipped_judged=5,
    )
    view = make_cell(response=response).domains[0]
    assert (view.retry, view.skipped_judged) == ("rewrite", 5)
    assert make_cell(response=make_demo_response()).domains[0].retry == ""


def test_a_record_made_before_the_retry_modes_still_loads(tmp_path):
    stored = json.loads(make_record([make_cell()], [make_question()]).model_dump_json())
    for view in stored["cells"][0]["domains"]:
        del view["retry"], view["skipped_judged"]
    path = tmp_path / "old.json"
    path.write_text(json.dumps(stored))
    loaded = load_record(path)
    assert loaded is not None
    assert (loaded.cells[0].domains[0].retry, loaded.cells[0].domains[0].skipped_judged) == ("", 0)


def test_a_cell_keeps_the_agents_own_judgement_and_whether_it_lowered_the_level():
    plain = make_cell(response=make_demo_response())
    view = plain.domains[0]
    assert (view.self_assessment, view.capped, plain.capped) == ("full", False, False)
    two = make_cell(
        response=make_demo_response(domains=("technical", "compliance"), support="none")
    )
    assert [d.self_assessment for d in two.domains] == ["none", "none"]
    capped = make_cell(response=make_demo_response(level="medium", support="partial", capped=True))
    assert capped.domains[0].capped
    assert capped.capped


def test_a_domain_that_did_not_answer_has_no_judgement_in_the_cell():
    cell = make_cell(response=make_demo_response(status="no_evidence", level="low", support=None))
    assert (cell.domains[0].self_assessment, cell.capped) == (None, False)


def test_a_record_made_before_the_judgement_existed_still_loads(tmp_path):
    record = make_record([make_cell()], [make_question()])
    stored = json.loads(record.model_dump_json())
    for view in stored["cells"][0]["domains"]:
        del view["self_assessment"], view["capped"]
    path = tmp_path / "old.json"
    path.write_text(json.dumps(stored))
    loaded = load_record(path)
    assert loaded is not None
    assert (loaded.cells[0].domains[0].self_assessment, loaded.cells[0].capped) == (None, False)


def test_the_trace_keeps_at_most_five_chunks_and_cuts_their_text():
    response = make_demo_response(hits=tuple(f"TECH-{n}" for n in range(8)))
    view = make_cell(response=response).domains[0]
    assert (view.retrieved, len(view.top)) == (8, 5)
    long = make_demo_response(hits=("TECH-1",))
    long.debug["traces"]["technical"]["retrieved"][0]["content"] = "word " * 200  # type: ignore[index]
    assert make_cell(response=long).domains[0].top[0].text.endswith("…")


def test_the_three_checks_of_a_good_answer_pass():
    cell = make_cell()
    assert cell.checks is not None
    assert (cell.checks.behaviour_ok, cell.checks.docs_ok, cell.checks.routing_ok) == (
        True,
        True,
        True,
    )
    assert cell.checks.winner_ok is None


def test_a_missing_document_wrong_routing_and_wrong_behaviour_fail_their_checks():
    question = make_question(expected_doc_ids=["TECH-1", "SEC-1"])
    cell = make_cell(question, response=make_demo_response(domains=("business",), level="low"))
    assert cell.checks is not None
    assert (cell.checks.behaviour_ok, cell.checks.docs_ok, cell.checks.routing_ok) == (
        False,
        False,
        False,
    )


def test_a_question_without_expected_documents_has_no_document_check():
    refusal = make_demo_response(in_scope=False, domains=(), level=None, cited=())
    cell = make_cell(
        make_question(expected_behaviour="out_of_scope", expected_domains=[], expected_doc_ids=[]),
        response=refusal,
    )
    assert cell.checks is not None
    assert cell.checks.docs_ok is None
    assert cell.checks.routing_ok is True  # nothing asked, nothing expected
    assert cell.confidence_level is None


def test_the_winner_of_a_conflict_is_checked_against_the_documents_on_each_side():
    question = make_question(
        expected_behaviour="conflict",
        expected_doc_ids=["WIKI", "POLICY"],
        expected_winner_doc_id="POLICY",
    )
    right = make_demo_response(conflicts=[make_conflict(1, 2)], cited=("POLICY", "WIKI"))
    wrong = make_demo_response(conflicts=[make_conflict(2, 1)], cited=("POLICY", "WIKI"))
    none = make_demo_response(cited=("POLICY",))
    results = [make_cell(question, response=r).checks for r in (right, wrong, none)]
    assert [c.winner_ok for c in results if c] == [True, False, False]
    cell = make_cell(question, response=right)
    assert cell.conflicts[0].winner_doc_ids == ["POLICY"]
    assert cell.conflicts[0].other_doc_ids == ["WIKI"]


def test_a_broken_cell_has_no_checks_and_an_error_cell_says_why():
    broken = make_cell(broken=True)
    assert (broken.status, broken.checks) == ("broken", None)
    error = error_cell(make_question(), "graded", "x" * 500, recorded_at="t", latency_ms=7)
    assert (error.status, error.behaviour, len(error.error or "")) == ("error", "error", 300)


def test_a_response_without_a_debug_payload_still_makes_a_cell():
    response = make_demo_response()
    response.debug = None
    cell = make_cell(response=response)
    assert (cell.calls, cell.domains[0].queries, cell.conflict_status) == (0, [], "none")


# ---- merging ----------------------------------------------------------------------------------

Q1, Q2 = make_question("q1"), make_question("q2")
QUESTIONS = [Q1, Q2]


def cell_at(question, preset, stamp, **changes) -> Cell:
    return make_cell(question, preset, recorded_at=f"2026-12-{stamp}T10:00:00+00:00", **changes)


def test_a_first_recording_has_its_cells_in_question_then_preset_order():
    cells = [
        cell_at(Q2, "graded", "10"),
        cell_at(Q1, "hyde", "10"),
        cell_at(Q1, "naive_2step", "10"),
    ]
    record = merge_cells(None, cells, meta=make_meta(), questions=QUESTIONS)
    assert [(c.question_id, c.preset) for c in record.cells] == [
        ("q1", "naive_2step"),
        ("q1", "hyde"),
        ("q2", "graded"),
    ]
    assert record.presets == ["naive_2step", "graded", "hyde"]


def test_a_rerun_replaces_only_its_cells_and_keeps_the_others_timestamps():
    first = merge_cells(
        None,
        [cell_at(Q1, "graded", "10"), cell_at(Q2, "graded", "10")],
        meta=make_meta(),
        questions=QUESTIONS,
    )
    again = cell_at(Q1, "graded", "11", cost_usd=0.5)
    record = merge_cells(first, [again], meta=make_meta(), questions=QUESTIONS)
    new, kept = record.cell("graded", "q1"), record.cell("graded", "q2")
    assert new is not None
    assert kept is not None
    assert (new.cost_usd, new.recorded_at[:10]) == (0.5, "2026-12-11")
    assert kept.recorded_at[:10] == "2026-12-10"
    assert record.meta.recorded_at[:10] == "2026-12-11"  # the newest cell


def test_a_failed_rerun_keeps_a_good_recording_but_replaces_a_bad_one():
    good = cell_at(Q1, "graded", "10")
    broken = cell_at(Q1, "graded", "11", broken=True)
    record = merge_cells(
        merge_cells(None, [good], meta=make_meta(), questions=QUESTIONS),
        [broken],
        meta=make_meta(),
        questions=QUESTIONS,
    )
    assert record.cells == [good]
    bad_first = merge_cells(None, [broken], meta=make_meta(), questions=QUESTIONS)
    healed = merge_cells(bad_first, [good], meta=make_meta(), questions=QUESTIONS)
    assert healed.cells == [good]
    still_bad = merge_cells(bad_first, [broken], meta=make_meta(), questions=QUESTIONS)
    assert still_bad.cells == [broken]


def test_cells_of_questions_that_left_the_set_are_dropped_and_flags_are_merged():
    first = merge_cells(
        None,
        [cell_at(Q1, "graded", "10"), cell_at(Q2, "graded", "10")],
        meta=make_meta(),
        questions=QUESTIONS,
    )
    meta = make_meta(presets={"hyde": {"query_transform": "hyde"}})
    record = merge_cells(first, [cell_at(Q1, "hyde", "11")], meta=meta, questions=[Q1])
    assert [(c.question_id, c.preset) for c in record.cells] == [("q1", "graded"), ("q1", "hyde")]
    assert list(record.meta.presets) == ["naive_2step", "graded", "hyde"]
    assert [q.id for q in record.questions] == ["q1"]


def test_metadata_differences_name_models_settings_and_flags():
    base = make_meta()
    assert base.differences(make_meta()) == []
    other = make_meta(
        models={"generator": "other"},
        settings={"conf_high": 0.9},
        presets={"graded": {"retry": False}, "naive_2step": {"retry": False}},
    )
    found = base.differences(other)
    assert len(found) == 3
    assert any("generator" in f for f in found)
    assert any("conf_high" in f for f in found)
    assert any("graded" in f for f in found)


# ---- files ------------------------------------------------------------------------------------


def test_a_missing_record_is_none_and_a_broken_one_is_a_configuration_error(tmp_path):
    assert load_record(tmp_path / "none.json") is None
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(ConfigurationError, match="not a valid strategy record"):
        load_record(bad)


def test_a_record_survives_a_round_trip_through_json(tmp_path):
    record = make_record([make_cell(), make_cell(preset="hyde")], [make_question()])
    path = tmp_path / "r.json"
    path.write_text(record.model_dump_json())
    assert load_record(path) == record


# ---- the numbers per preset -------------------------------------------------------------------


def test_the_summary_counts_checks_and_averages_only_finished_runs():
    q_ok = make_question("q1")
    q_gap = make_question("q2", expected_behaviour="no_evidence", expected_doc_ids=[])
    cells = [
        make_cell(q_ok, "graded"),
        make_cell(
            q_gap, "graded", make_demo_response(level="high", total_ms=3500, models={"m": 2})
        ),
    ]
    record = make_record(cells, [q_ok, q_gap])
    summary = summarize_preset(record, "graded")
    assert summary.cells == 2
    assert (summary.behaviour_ok, summary.docs_ok, summary.docs_checked) == (1, 1, 1)
    assert summary.routing_ok == 2
    assert summary.median_latency_ms == pytest.approx(2500)
    assert summary.mean_calls == pytest.approx(3.0)
    assert summary.mean_tokens == pytest.approx(1200)
    assert summary.mean_cost_usd == pytest.approx(0.002)


def test_error_and_broken_cells_count_as_failed_and_stay_out_of_the_averages():
    q = make_question()
    record = make_record(
        [
            make_cell(q, "hyde", broken=True),
            error_cell(make_question("q2"), "hyde", "x", recorded_at="t"),
        ],
        [q, make_question("q2")],
    )
    summary = summarize_preset(record, "hyde")
    assert (summary.failed, summary.behaviour_ok, summary.routing_ok) == (2, 0, 0)
    assert summary.median_latency_ms is None
    assert summary.mean_cost_usd is None
    assert summarize_preset(record, "absent").cells == 0


def test_conflict_views_are_plain_data():
    view = ConflictView(topic="t", resolved=True, policy_conflict=False, reason="r")
    assert view.winner_doc_ids == []
