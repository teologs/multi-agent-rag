from rag_system.report import agent_ms_sum, format_report
from rag_system.schemas import CitationOut, DomainStatus, QueryResponse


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
