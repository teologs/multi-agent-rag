from rag_system.report import (
    agent_ms_sum,
    citation_labels,
    format_report,
    part_suffixes,
    section_labels,
)
from rag_system.schemas import (
    CitationOut,
    ConfidenceOut,
    ConflictOut,
    DomainConfidenceOut,
    DomainStatus,
    EscalationItem,
    EscalationOut,
    QueryResponse,
)


def response(**overrides) -> QueryResponse:
    fields = {
        "query_id": "q1",
        "in_scope": True,
        "answer": "Deploy with the pipeline [1].",
        "citations": [
            CitationOut(
                marker=1,
                chunk_id="c",
                doc_id="TECH-DEP-001",
                version=1,
                title="Deployment",
                section="Steps",
                domain="technical",
                snippet="s",
            )
        ],
        "domains": [
            DomainStatus(
                domain="technical",
                sub_query="q",
                status="answered",
                latency_ms=900,
                citations_used=1,
            ),
            DomainStatus(domain="compliance", sub_query="q", status="timeout", latency_ms=1000),
            DomainStatus(domain="business", sub_query="q", status="unavailable"),
        ],
        "total_ms": 1300,
    }
    return QueryResponse(**{**fields, **overrides})


def test_the_agent_latencies_are_summed_and_unavailable_domains_count_as_zero():
    assert agent_ms_sum(response()) == 1900


def test_the_report_lists_answer_citations_domains_and_timing():
    text = format_report(response())
    assert text.startswith("Deploy with the pipeline [1].")
    assert "[1] TECH-DEP-001 v1 (technical): Deployment > Steps" in text
    assert "technical   answered        900 ms  cited 1" in text
    assert "business    unavailable          -  cited 0" in text
    assert "Timing: total 1300 ms, agents summed 1900 ms" in text


def test_an_out_of_scope_reply_has_no_empty_sections():
    text = format_report(response(citations=[], domains=[], answer="Out of scope."))
    assert text == "Out of scope."


def test_a_classifier_fallback_is_mentioned():
    assert "classifier failed" in format_report(response(classification_fallback=True))


def test_confidence_conflicts_and_escalations_are_listed():
    text = format_report(
        response(
            confidence=ConfidenceOut(
                score=0.55,
                level="medium",
                per_domain={
                    "technical": DomainConfidenceOut(
                        score=0.55, level="medium", reasons=["retry was needed"]
                    )
                },
            ),
            conflicts=[
                ConflictOut(
                    topic="reviewers",
                    resolved=True,
                    winner_markers=[1],
                    other_markers=[2],
                    reason="official policy outranks a wiki page",
                    policy_conflict=False,
                ),
                ConflictOut(
                    topic="retention",
                    resolved=False,
                    winner_markers=[],
                    other_markers=[1, 2],
                    reason="scores within 15%: unresolved",
                    policy_conflict=True,
                ),
            ],
            escalation=EscalationOut(
                required=True,
                items=[
                    EscalationItem(
                        domain="compliance",
                        reason="no_evidence",
                        sub_query="q",
                        suggested_contact="Compliance office",
                    )
                ],
            ),
        )
    )
    assert "Confidence: medium (0.55)" in text
    assert "technical   medium  0.55 - retry was needed" in text
    assert "Conflict: reviewers: prefer [1]: official policy outranks a wiki page" in text
    assert "Conflict: retention: unresolved (policy conflict): scores within 15%" in text
    assert "Escalation: compliance no_evidence (no ticket) -> Compliance office" in text


def source(section: str, *, title: str = "Deployment", doc_id: str = "D1", version: int = 1):
    return CitationOut(
        marker=1,
        chunk_id=f"{doc_id}-{section}",
        doc_id=doc_id,
        version=version,
        title=title,
        section=section,
        domain="technical",
        snippet="s",
    )


def test_a_section_path_that_starts_with_the_title_does_not_repeat_it():
    cited = source("Deployment > Prerequisites")
    assert citation_labels([cited]) == ["Deployment > Prerequisites"]
    assert section_labels([cited]) == ["Prerequisites"]


def test_a_section_path_without_the_title_is_placed_under_it():
    assert citation_labels([source("Prerequisites")]) == ["Deployment > Prerequisites"]
    assert section_labels([source("Prerequisites")]) == ["Prerequisites"]


def test_a_section_that_is_only_the_title_prints_the_title_once():
    assert citation_labels([source("Deployment")]) == ["Deployment"]


def test_a_title_that_is_only_a_prefix_of_the_section_is_not_stripped():
    assert citation_labels([source("Deployment notes > Steps")]) == [
        "Deployment > Deployment notes > Steps"
    ]


def test_chunks_of_the_same_section_are_numbered_as_parts():
    two = [source("Steps"), source("Steps")]
    assert part_suffixes(two) == [" (part 1)", " (part 2)"]
    three = [source("Steps"), source("Other"), source("Steps"), source("Steps")]
    assert part_suffixes(three) == [" (part 1)", "", " (part 2)", " (part 3)"]
    assert citation_labels(two) == ["Deployment > Steps (part 1)", "Deployment > Steps (part 2)"]


def test_no_part_number_when_nothing_repeats():
    assert part_suffixes([source("Steps"), source("Other")]) == ["", ""]


def test_the_same_section_in_another_document_or_version_is_not_a_part():
    cited = [source("Steps"), source("Steps", doc_id="D2"), source("Steps", version=2)]
    assert part_suffixes(cited) == ["", "", ""]


def test_the_report_numbers_repeated_sections():
    text = format_report(response(citations=[source("Steps"), source("Steps")]))
    assert "Deployment > Steps (part 1)" in text
    assert "Deployment > Steps (part 2)" in text
