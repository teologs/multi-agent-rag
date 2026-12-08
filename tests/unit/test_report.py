from rag_system.report import agent_ms_sum, format_report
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
    assert "[1] TECH-DEP-001 v1 (technical): Deployment, Steps" in text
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
