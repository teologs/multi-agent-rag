"""Scoring: hand-computed expected values for every metric."""

import pytest

from rag_system.evaluation.golden import SupportRef
from rag_system.evaluation.metrics import (
    behaviour_scores,
    citation_scores,
    fact_recall,
    faithfulness,
    leaked,
    retrieval_scores,
    routing_scores,
    score_record,
)
from rag_system.evaluation.results import ConflictInfo, DomainOutcome, error_record
from tests.eval_run_fakes import hit, judged, make_item, make_record, no_evidence_item


def outcome(domain: str, *hits, status="answered", level="high") -> DomainOutcome:
    return DomainOutcome(domain=domain, status=status, level=level, retrieved=list(hits))


@pytest.mark.parametrize(
    ("hits", "expected_mrr", "hit_at_5", "recall_at_5"),
    [
        ([hit("a", 1), hit("b", 2), hit("c-good", 3)], 1 / 3, 1.0, 1.0),
        ([hit("a", 1), hit("b", 2)], 0.0, 0.0, 0.0),
        (
            [hit("a", 1)] + [hit(f"x{n}", n) for n in range(2, 6)] + [hit("c-good", 6)],
            1 / 6,
            0.0,
            0.0,
        ),
    ],
)
def test_mrr_hit_and_recall_follow_the_rank_of_the_first_supporting_chunk(
    hits, expected_mrr, hit_at_5, recall_at_5
):
    record = make_record(domains=[outcome("technical", *hits)])
    scores = retrieval_scores(make_item(), record)
    assert scores["mrr"] == pytest.approx(expected_mrr)
    assert scores["hit@5"] == hit_at_5
    assert scores["recall@5"] == recall_at_5


def test_with_several_supporting_chunks_the_first_hit_ranks_and_recall_counts_the_share():
    item = make_item(supporting=[SupportRef(doc_id="D", version=1, chunk_ids=["s1", "s2", "s3"])])
    record = make_record(domains=[outcome("technical", hit("x", 1), hit("s2", 2), hit("s1", 3))])
    scores = retrieval_scores(item, record)
    assert scores["mrr"] == 0.5
    assert scores["recall@5"] == pytest.approx(2 / 3)


def test_a_supporting_reference_without_chunk_ids_falls_back_to_its_document():
    item = make_item(supporting=[SupportRef(doc_id="TECH-9", version=1, chunk_ids=[])])
    record = make_record(
        domains=[outcome("technical", hit("a", 1, "OTHER"), hit("b", 2, "TECH-9"))]
    )
    assert retrieval_scores(item, record)["mrr"] == 0.5


def test_the_domains_lists_are_merged_by_each_domains_own_rank():
    record = make_record(
        domains=[
            outcome("business", hit("b1", 1, "B"), hit("b2", 2, "B")),
            outcome("technical", hit("x", 1), hit("c-good", 2)),
        ]
    )
    # merged order: b1 (rank 1, business), x (1, technical), b2 (2), c-good (2): rank 4
    assert retrieval_scores(make_item(), record)["mrr"] == 0.25


def test_items_without_supporting_chunks_have_no_retrieval_scores():
    scores = retrieval_scores(no_evidence_item(), make_record())
    assert scores == {"hit@5": None, "mrr": None, "recall@5": None}


@pytest.mark.parametrize(
    ("routed", "expected", "exact", "precision", "recall"),
    [
        (["technical"], ["technical"], 1.0, 1.0, 1.0),
        (["business", "technical"], ["technical"], 0.0, 0.5, 1.0),
        (["business"], ["business", "technical"], 0.0, 1.0, 0.5),
        ([], ["technical"], 0.0, None, 0.0),
    ],
)
def test_routing_set_metrics(routed, expected, exact, precision, recall):
    item = make_item(expected_domains=expected)
    scores = routing_scores(item, make_record(routed=routed))
    assert (scores["routing_exact"], scores["routing_precision"], scores["routing_recall"]) == (
        exact,
        precision,
        recall,
    )


def test_out_of_scope_expects_an_empty_set_and_has_no_precision_or_recall():
    item = make_item(
        qtype="out_of_scope",
        expected_behaviour="out_of_scope",
        expected_domains=[],
        supporting=[],
        key_facts=[],
    )
    right = routing_scores(item, make_record(routed=[]))
    wrong = routing_scores(item, make_record(routed=["technical"]))
    assert right == {"routing_exact": 1.0, "routing_precision": None, "routing_recall": None}
    assert wrong["routing_exact"] == 0.0
    assert wrong["routing_precision"] == 0.0


def test_the_leak_rule_is_a_cited_answer_at_high_or_medium_confidence():
    assert leaked(make_record(domains=[outcome("technical", level="high")]))
    assert leaked(make_record(domains=[outcome("technical", level="medium")]))
    assert not leaked(make_record(domains=[outcome("technical", level="low")]))
    assert not leaked(
        make_record(domains=[outcome("technical", status="no_evidence", level="low")])
    )


def test_unanswerable_items_count_a_leak_and_answerable_ones_have_no_leak_value():
    leaking = behaviour_scores(no_evidence_item(), make_record(escalation_required=True))
    clean = behaviour_scores(
        no_evidence_item(),
        make_record(
            domains=[outcome("technical", status="no_evidence", level="low")],
            escalation_required=True,
        ),
    )
    assert leaking["unanswerable_leak_rate"] == 1.0
    assert leaking["behaviour_accuracy"] == 0.0
    assert clean["unanswerable_leak_rate"] == 0.0
    assert clean["behaviour_accuracy"] == 1.0
    assert behaviour_scores(make_item(), make_record())["unanswerable_leak_rate"] is None


def test_an_unanswerable_item_needs_the_escalation_too():
    record = make_record(
        domains=[outcome("technical", status="no_evidence", level="low")],
        escalation_required=False,
    )
    assert behaviour_scores(no_evidence_item(), record)["behaviour_accuracy"] == 0.0


def test_out_of_scope_behaviour_is_a_refusal():
    item = make_item(
        qtype="out_of_scope", expected_behaviour="out_of_scope", expected_domains=[],
        supporting=[], key_facts=[],
    )  # fmt: skip
    assert behaviour_scores(item, make_record(in_scope=False))["behaviour_accuracy"] == 1.0
    assert behaviour_scores(item, make_record())["behaviour_accuracy"] == 0.0


def conflict_item():
    return make_item(
        qtype="conflict", expected_behaviour="conflict", expected_winner_doc_id="TECH-1"
    )


def test_a_conflict_is_judged_by_its_answer_and_detection_is_reported_apart():
    good = make_record(judge=judged("missing", "present", follows_winner=True))  # nothing reported
    scores = behaviour_scores(conflict_item(), good)
    assert scores["behaviour_accuracy"] == 1.0  # the answer gives the winning version
    assert scores["conflict_detected"] == 0.0  # and nobody noticed a conflict
    assert scores["conflict_winner_ok"] is None


def test_a_conflict_answer_that_gives_the_losing_side_is_wrong_even_when_detected():
    record = make_record(
        judge=judged("present", "present", follows_winner=False),
        conflicts=[ConflictInfo(resolved=True, winner_doc_ids=["TECH-1"])],
    )
    scores = behaviour_scores(conflict_item(), record)
    assert scores["behaviour_accuracy"] == 0.0
    assert scores["conflict_detected"] == 1.0
    assert scores["conflict_winner_ok"] == 1.0


def test_a_conflict_without_a_judge_verdict_is_not_scored_instead_of_failed():
    assert behaviour_scores(conflict_item(), make_record())["behaviour_accuracy"] is None


def test_a_conflict_that_cited_nothing_fails():
    record = make_record(citations=[], answer="No.", judge=judged("missing", "missing"))
    assert behaviour_scores(conflict_item(), record)["behaviour_accuracy"] == 0.0


def test_fact_recall_counts_partial_as_half_and_none_when_unjudged():
    assert fact_recall(make_record(judge=judged("present", "partial"))) == 0.75
    assert fact_recall(make_record(judge=judged("missing", "contradicted"))) == 0.0
    assert fact_recall(make_record()) is None


def test_a_sentence_without_a_marker_is_unsupported_whatever_the_judge_says():
    record = make_record(judge=judged("present", "present"))
    record.judge.sentences[0].markers = []  # type: ignore[union-attr]
    assert faithfulness(record) == 0.0
    assert (
        faithfulness(
            make_record(
                judge=judged("present", "present"),
            )
        )
        == 1.0
    )
    assert faithfulness(make_record()) is None


def test_citation_validity_is_the_share_of_markers_that_exist():
    record = make_record(answer="One. [1] Two. [1]", removed_markers=2)
    assert citation_scores(record)["citation_validity"] == 0.5
    assert (
        citation_scores(make_record(citations=[], answer="No markers here at all."))[
            "citation_validity"
        ]
        is None
    )


def test_an_error_record_fails_behaviour_and_nothing_else():
    scores = score_record(make_item(), error_record("q1", 0, "timeout"))
    assert scores["behaviour_accuracy"] == 0.0
    assert scores["error_rate"] == 1.0
    assert scores["routing_exact"] is None
    assert scores["fact_recall"] is None


def test_an_answer_item_the_system_did_not_answer_has_zero_fact_recall_without_a_judge():
    record = make_record(citations=[], answer="I could not answer this.")
    scores = score_record(make_item(), record)
    assert scores["fact_recall"] == 0.0
    assert scores["behaviour_accuracy"] == 0.0


def test_a_judge_failure_leaves_the_answer_metrics_missing_not_zero():
    scores = score_record(make_item(), make_record(judge_error="boom"))
    assert scores["fact_recall"] is None
    assert scores["faithfulness"] is None
    assert scores["behaviour_accuracy"] == 1.0
