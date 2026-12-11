"""Conflict resolution: pure scoring of the sides of a conflict."""

import itertools
from datetime import date

import pytest

from rag_system.confidence import ConfidenceThresholds
from rag_system.conflict_resolution import resolve_conflicts
from rag_system.conflicts import ConflictReport, DetectedConflict
from rag_system.domains import DOMAINS
from rag_system.records import DocumentKey
from rag_system.schemas import Citation, Claim, DomainAnswer

T = ConfidenceThresholds(high=0.7, low=0.4, sim_low=0.2, sim_high=0.6)
AUTHORITY = {"official": 1.0, "wiki": 0.5}
OLD, NEW = date(2025, 3, 10), date(2026, 6, 1)


def side(  # noqa: PLR0913 - a test factory with one keyword per scoring factor
    domain: str,
    doc_id: str,
    *,
    authority="official",
    effective: date | None = OLD,
    similarity: float | None = 0.6,
    n: int = 0,
) -> DomainAnswer:
    citation = Citation(
        chunk_id=f"{doc_id}-chunk",
        doc_id=doc_id,
        version=1,
        title="t",
        section="s",
        authority=authority,
        snippet="",
        effective_date=effective,
        similarity=similarity,
    )
    return DomainAnswer(
        domain=domain,
        sub_query="q",
        status="answered",
        answer="a",
        claims=[Claim(claim_id=f"{domain}:{n}", text=f"text of {doc_id}", citations=[citation])],
    )


def report(*ids: str) -> ConflictReport:
    return ConflictReport(
        conflicts=[DetectedConflict(topic="topic", claim_ids=list(ids), explanation="why")]
    )


PRECEDENCE = {name.value: config.precedence for name, config in DOMAINS.items()}


def resolve(  # noqa: PLR0913 - the tests vary each scoring input on its own
    answers,
    ids=("technical:0", "compliance:0"),
    *,
    weights=None,
    margin=0.15,
    precedence=None,
    documents=None,
):
    return resolve_conflicts(
        report(*ids),
        answers,
        weights or {},
        authority_weights=AUTHORITY,
        margin=margin,
        thresholds=T,
        precedence=precedence,
        document_weights=documents,
    )


def only(resolutions):
    assert len(resolutions) == 1
    return resolutions[0]


def test_an_official_source_beats_a_wiki_page():
    wiki = side("technical", "WIKI", authority="wiki")
    policy = side("compliance", "POLICY")
    result = only(resolve([wiki, policy]))
    assert result.resolved
    assert (result.winner_claim_ids, result.winner_doc_ids) == (["compliance:0"], ["POLICY"])
    assert (result.other_claim_ids, result.other_doc_ids) == (["technical:0"], ["WIKI"])
    assert result.reason == "official policy outranks a wiki page"
    assert not result.policy_conflict
    assert result.domains == ["compliance", "technical"]


def test_the_newer_source_beats_the_older_one_at_equal_authority():
    result = only(
        resolve([side("technical", "OLD", effective=OLD), side("compliance", "NEW", effective=NEW)])
    )
    assert result.resolved
    assert result.winner_doc_ids == ["NEW"]
    assert result.reason == "newer effective date (2026-06-01 vs 2025-03-10)"


def test_two_official_sources_are_a_policy_conflict_even_when_recency_picks_a_winner():
    result = only(
        resolve([side("technical", "OLD", effective=OLD), side("compliance", "NEW", effective=NEW)])
    )
    assert result.resolved
    assert result.policy_conflict


def test_a_wiki_against_an_official_source_is_not_a_policy_conflict():
    result = only(resolve([side("technical", "W", authority="wiki"), side("compliance", "P")]))
    assert not result.policy_conflict


def test_scores_within_the_margin_stay_unresolved():
    close = [side("technical", "A", similarity=0.6), side("compliance", "B", similarity=0.55)]
    result = only(resolve(close))
    assert not result.resolved
    assert result.reason == "scores within 15%: unresolved"
    assert result.winner_claim_ids == []
    assert result.other_claim_ids == ["compliance:0", "technical:0"]
    assert result.other_doc_ids == ["A", "B"]


def test_exactly_equal_scores_are_unresolved_even_without_a_margin():
    equal = [side("technical", "A"), side("compliance", "B")]
    assert not only(resolve(equal, margin=0)).resolved


def test_evidence_below_the_similarity_floor_resolves_nothing():
    nothing = [side("technical", "A", similarity=0.1), side("compliance", "B", similarity=0.0)]
    result = only(resolve(nothing))
    assert (result.resolved, result.reason) == (
        False,
        "no usable evidence on either side: unresolved",
    )


def test_a_missing_date_gets_the_neutral_factor():
    dated_new = side("technical", "NEW", effective=NEW)
    undated = side("compliance", "UNKNOWN", effective=None)
    older = side("business", "OLD", effective=OLD)
    # unknown (0.9) is worse than the newest (1.0) ...
    first = only(resolve([dated_new, undated], margin=0.05))
    assert first.winner_doc_ids == ["NEW"]
    assert first.reason == "newer effective date (2026-06-01 vs unknown)"
    # ... and better than an older date (0.8), when a newer date exists in the conflict
    wiki_new = side("technical", "WIKI", authority="wiki", effective=NEW)
    ids = ("technical:0", "compliance:0", "business:0")
    second = only(resolve([wiki_new, undated, older], ids, margin=0.05))
    assert second.winner_doc_ids == ["UNKNOWN"]


def test_a_missing_similarity_counts_as_half_strength():
    unknown = side("technical", "U", similarity=None)  # strength 0.5
    strong = side("compliance", "S", similarity=0.6)  # strength 1.0
    result = only(resolve([unknown, strong]))
    assert result.winner_doc_ids == ["S"]


def test_the_reason_names_the_factor_that_differed_most():
    closer = only(
        resolve([side("technical", "FAR", similarity=0.3), side("compliance", "NEAR")], margin=0.1)
    )
    assert closer.reason == "closer match to the question (0.60 vs 0.30)"
    reliable = only(
        resolve(
            [side("technical", "A"), side("compliance", "B")],
            weights={"technical": 0.5, "compliance": 1.0},
        )
    )
    assert reliable.winner_doc_ids == ["B"]
    assert reliable.reason == "more reliable domain (weight 1.00 vs 0.50)"


def test_the_reliability_weight_can_overturn_authority():
    wiki = side("technical", "WIKI", authority="wiki")
    policy = side("compliance", "POLICY")
    result = only(resolve([wiki, policy], weights={"compliance": 0.4}))
    assert result.winner_doc_ids == ["WIKI"]  # 0.5 x 1.0 beats 1.0 x 0.4
    assert result.reason == "more reliable domain (weight 1.00 vs 0.40)"


def test_claims_of_one_source_form_one_side():
    two_claims = side("technical", "SAME")
    two_claims.claims.append(two_claims.claims[0].model_copy(update={"claim_id": "technical:1"}))
    policy = side("compliance", "OTHER", authority="wiki")
    result = only(resolve([two_claims, policy], ("technical:0", "technical:1", "compliance:0")))
    assert result.winner_claim_ids == ["technical:0", "technical:1"]
    assert result.other_claim_ids == ["compliance:0"]


def test_claims_resting_on_one_source_are_unresolved():
    one = side("technical", "SAME")
    one.claims.append(one.claims[0].model_copy(update={"claim_id": "technical:1"}))
    result = only(resolve([one], ("technical:0", "technical:1")))
    assert (result.resolved, result.reason) == (
        False,
        "the claims rest on the same source: unresolved",
    )


def test_unknown_claim_ids_and_domains_that_did_not_answer_are_ignored():
    failed = side("compliance", "X").model_copy(update={"status": "error"})
    result = only(resolve([side("technical", "A"), failed], ("technical:0", "compliance:0", "x:1")))
    assert result.claim_ids == ["technical:0"]
    assert not result.resolved


@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
def test_the_result_does_not_depend_on_the_input_order(order):
    answers = [
        side("technical", "A", authority="wiki"),
        side("compliance", "B", effective=NEW),
        side("business", "C", effective=OLD),
    ]
    ids = ["technical:0", "compliance:0", "business:0"]
    shuffled = resolve([answers[i] for i in order], [ids[i] for i in order])
    baseline = resolve(answers, ids)
    assert shuffled == baseline


def test_several_conflicts_are_ordered_by_their_claims():
    many = ConflictReport(
        conflicts=[
            DetectedConflict(
                topic="second", claim_ids=["technical:0", "business:0"], explanation=""
            ),
            DetectedConflict(
                topic="first", claim_ids=["business:0", "compliance:0"], explanation=""
            ),
        ]
    )
    answers = [side("technical", "A"), side("compliance", "B"), side("business", "C")]
    resolved = resolve_conflicts(
        many, answers, {}, authority_weights=AUTHORITY, margin=0.15, thresholds=T
    )
    assert [r.topic for r in resolved] == ["first", "second"]


def test_no_conflicts_gives_no_resolutions():
    assert (
        resolve_conflicts(
            ConflictReport(status="skipped"),
            [],
            {},
            authority_weights=AUTHORITY,
            margin=0.15,
            thresholds=T,
        )
        == []
    )


# ---- domain precedence and document reliability -----------------------------------------


def test_the_configured_precedence_puts_compliance_above_technical_and_business():
    assert PRECEDENCE == {"technical": 0.8, "business": 0.8, "compliance": 1.0}


def test_compliance_wins_over_technical_at_equal_authority_recency_and_similarity():
    equal = [side("technical", "HOWTO"), side("compliance", "POLICY")]
    result = only(resolve(equal, precedence=PRECEDENCE))
    assert result.resolved  # 1.0 against 0.8 is more than the 15% margin
    assert result.winner_doc_ids == ["POLICY"]
    assert result.reason == "compliance outranks technical (domain precedence 1.00 vs 0.80)"


def test_without_a_precedence_equal_sources_stay_unresolved():
    assert not only(resolve([side("technical", "A"), side("compliance", "B")])).resolved


def test_technical_and_business_have_the_same_precedence_so_nothing_is_preferred():
    equal = [side("technical", "A"), side("business", "B")]
    assert not only(resolve(equal, ("technical:0", "business:0"), precedence=PRECEDENCE)).resolved


def test_a_newer_technical_page_offsets_the_precedence_of_an_older_compliance_one():
    answers = [
        side("technical", "NEW", effective=NEW, similarity=0.6),
        side("compliance", "OLD", effective=OLD, similarity=0.6),
    ]
    # recency 1.0 x 0.8 against 0.8 x 1.0: the importance of the domain does not decide alone
    result = only(resolve(answers, precedence=PRECEDENCE))
    assert not result.resolved


def test_official_policy_still_beats_a_wiki_page_by_authority_first():
    result = only(
        resolve(
            [side("technical", "W", authority="wiki"), side("compliance", "P")],
            precedence=PRECEDENCE,
        )
    )
    assert result.winner_doc_ids == ["P"]
    assert result.reason == "official policy outranks a wiki page"


def test_a_distrusted_document_loses_to_another_document_of_the_same_domain():
    both = [side("compliance", "CMP-RET-001", n=0), side("compliance", "CMP-RET-002", n=1)]
    # two claims of one domain: the answer holds both, the claim ids tell them apart
    merged = [
        DomainAnswer(
            domain="compliance",
            sub_query="q",
            status="answered",
            answer="a",
            claims=[both[0].claims[0], both[1].claims[0]],
        )
    ]
    ids = ("compliance:0", "compliance:1")
    even = only(resolve(merged, ids, precedence=PRECEDENCE))
    assert not even.resolved  # nothing tells the two official documents apart
    distrusted = {DocumentKey("CMP-RET-002", 1): 0.41}
    result = only(resolve(merged, ids, precedence=PRECEDENCE, documents=distrusted))
    assert result.resolved
    assert result.winner_doc_ids == ["CMP-RET-001"]
    assert result.reason == "document CMP-RET-002 v1 is distrusted (0.41)"
    assert result.policy_conflict  # two official documents: a person still has to fix it


def test_the_document_weight_is_per_version():
    sides = [side("technical", "DOC-A"), side("business", "DOC-B")]
    ids = ("technical:0", "business:0")
    other_version = {DocumentKey("DOC-A", 2): 0.2}
    assert not only(resolve(sides, ids, documents=other_version)).resolved  # v1 is untouched
    this_version = {DocumentKey("DOC-A", 1): 0.2}
    assert only(resolve(sides, ids, documents=this_version)).winner_doc_ids == ["DOC-B"]


def test_the_document_weight_of_the_best_citation_decides_the_side():
    wiki = side("technical", "WIKI", authority="wiki")
    policy = side("compliance", "POLICY")
    result = only(resolve([wiki, policy], documents={DocumentKey("POLICY", 1): 0.3}))
    # the policy is official (1.0) but its document is distrusted (0.3): the wiki (0.5) wins
    assert result.winner_doc_ids == ["WIKI"]
    assert result.reason == "document POLICY v1 is distrusted (0.30)"
