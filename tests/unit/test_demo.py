"""The notebook's display helpers, with fixture responses and a recording ``display``."""

import json
import logging
from typing import Any, cast

import pytest

from rag_system import demo
from rag_system.config import Settings, mask_dsn
from rag_system.knowledge_base import KnowledgeBaseService
from rag_system.models import DocStatus, DocumentRecord, Domain
from rag_system.records import (
    DocumentKey,
    DocumentWeight,
    DomainMetrics,
    FeedbackComment,
    FlaggedDocument,
    MetricsReport,
)
from rag_system.schemas import (
    CitationOut,
    Claim,
    ConfidenceOut,
    ConflictOut,
    DomainAnswer,
    DomainConfidenceOut,
    DomainStatus,
    EscalationItem,
    EscalationOut,
    QueryResponse,
)
from tests.fakes import InMemoryVectorStore, make_chunk
from tests.unit.test_orchestrator import Harness, classification
from tests.unit.test_report import response


@pytest.fixture
def shown(monkeypatch) -> list[object]:
    """Everything passed to ``display`` during a test."""
    shown: list[object] = []
    monkeypatch.setattr(demo, "display", shown.append)
    return shown


def settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


async def store_with(*domains: Domain) -> InMemoryVectorStore:
    store = InMemoryVectorStore()
    for domain in domains:
        record = DocumentRecord(doc_id=f"DOC-{domain.value}", domain=domain, title="T")
        await store.add_document(record, [])
    return store


def database(monkeypatch, state: dict[str, str]) -> None:
    async def fake(dsn: str) -> dict[str, str]:
        return state

    monkeypatch.setattr(demo, "check_database", fake)


# ---- ensure_ready ---------------------------------------------------------------------


async def test_ready_when_the_database_is_up_and_every_enabled_domain_has_documents(monkeypatch):
    database(monkeypatch, {"postgres": "ok", "pgvector": "ok"})
    store = await store_with(Domain.TECHNICAL, Domain.COMPLIANCE)
    counts = await demo.ensure_ready(settings(enabled_domains=["technical", "compliance"]), store)
    assert counts == {Domain.TECHNICAL: 1, Domain.COMPLIANCE: 1}


async def test_a_disabled_domain_without_documents_is_not_a_problem(monkeypatch):
    database(monkeypatch, {"postgres": "ok"})
    store = await store_with(Domain.TECHNICAL)
    assert await demo.ensure_ready(settings(enabled_domains=["technical"]), store)


async def test_a_retired_version_does_not_count_as_a_document(monkeypatch):
    database(monkeypatch, {"postgres": "ok"})
    store = InMemoryVectorStore()
    for version, status in ((1, DocStatus.RETIRED), (2, DocStatus.ACTIVE)):
        record = DocumentRecord(
            doc_id="TECH-1", domain=Domain.TECHNICAL, title="T", version=version, status=status
        )
        await store.add_document(record, [])
    only_technical = settings(enabled_domains=["technical"])
    assert await demo.ensure_ready(only_technical, store) == {Domain.TECHNICAL: 1}


async def test_a_domain_with_only_retired_documents_is_not_ready(monkeypatch):
    database(monkeypatch, {"postgres": "ok"})
    store = InMemoryVectorStore()
    retired = DocumentRecord(
        doc_id="TECH-1", domain=Domain.TECHNICAL, title="T", status=DocStatus.RETIRED
    )
    await store.add_document(retired, [])
    with pytest.raises(demo.NotReadyError, match="technical"):
        await demo.ensure_ready(settings(enabled_domains=["technical"]), store)


async def test_an_unreachable_database_says_how_to_start_it(monkeypatch):
    database(monkeypatch, {"postgres": "error: OperationalError", "pgvector": "unknown"})
    with pytest.raises(demo.NotReadyError, match="uv run poe up"):
        await demo.ensure_ready(settings(), await store_with())


async def test_an_empty_knowledge_base_says_how_to_seed_it(monkeypatch):
    database(monkeypatch, {"postgres": "ok", "pgvector": "ok"})
    store = await store_with(Domain.TECHNICAL)
    with pytest.raises(demo.NotReadyError, match=r"\['business', 'compliance'\].*uv run poe seed"):
        await demo.ensure_ready(settings(), store)


# ---- settings -------------------------------------------------------------------------


def test_the_key_settings_group_the_roles_by_model_and_effort():
    rows = dict(
        demo.key_settings_rows(
            settings(
                llm_primary_model="gpt-5-nano",
                llm_reasoning_effort="minimal",
                llm_reasoning_effort_by_role={"generator": "low", "synthesis": "low"},
                llm_conflict_model="gpt-5.4-nano",
                llm_fallback_model="gpt-5-mini",
                conf_high=0.85,
                conf_low=0.4,
                routing_guard_similarity=0.5,
                routing_secondary_weight=0.8,
            )
        )
    )
    assert rows["classifier, grader, rewriter, reranker, review"] == (
        "gpt-5-nano, reasoning effort minimal"
    )
    assert rows["generator, synthesis"] == "gpt-5-nano, reasoning effort low"
    assert rows["conflict"] == "gpt-5.4-nano, reasoning effort minimal"
    assert rows["fallback model"].startswith("gpt-5-mini")
    assert rows["confidence levels"] == "high from 0.85, low below 0.4, medium between"
    assert rows["pipeline preset"] == "graded"
    assert "at least 0.5 close" in rows["routing guard"]
    assert "multiplied by 0.8" in rows["routing guard"]
    assert "incorrect flag moves that document's weight 20% of the way to 0" in rows["learning"]
    assert "at least 2 agreeing reports" in rows["learning"]
    assert "between 0.2 and 1" in rows["learning"]


def test_the_key_settings_are_a_short_table_without_secrets(shown):
    demo.show_key_settings(settings(openai_api_key="sk-secret-value"))
    text = shown[0].data
    assert "sk-secret-value" not in text
    assert text.count("<tr>") < 15


def test_secrets_and_the_database_password_are_masked():
    data = demo.masked_settings(settings(postgres_dsn="postgresql://rag:hunter2@db:5432/rag"))
    text = str(data)
    assert "sk-test" not in text
    assert "hunter2" not in text
    assert "password=***" in data["postgres_dsn"]
    assert "host=db" in data["postgres_dsn"]
    assert data["llm_primary_model"] == "primary-model"


@pytest.mark.parametrize(
    "dsn",
    [
        "postgresql://rag:hunter2@db:5432/rag",
        "postgresql://rag@db/rag?password=hunter2",
        "host=db user=rag password=hunter2 dbname=rag",
        "host=db user=rag password='hunter2' dbname=rag",
    ],
)
def test_the_password_is_hidden_in_every_dsn_form(dsn):
    masked = mask_dsn(dsn)
    assert "hunter2" not in masked
    assert "password=***" in masked


def test_a_dsn_without_a_password_keeps_its_parts():
    assert mask_dsn("postgresql://localhost/rag") == "dbname=rag host=localhost"


def test_an_unparseable_dsn_is_hidden_completely():
    assert "hunter2" not in mask_dsn("password=hunter2 = = broken")


# ---- rendering ------------------------------------------------------------------------


def test_the_tables_escape_html_and_show_dashes_for_missing_latency():
    r = response()
    r.domains[0].sub_query = "<script>x</script>"
    html_text = demo.domains_table(r)
    assert "&lt;script&gt;" in html_text
    assert "<script>" not in html_text
    assert "<td>-</td>" in html_text  # the unavailable domain has no latency
    assert "TECH-DEP-001: Deployment" in demo.citations_table(r)


def test_the_citations_table_numbers_repeated_sections_and_drops_the_title_from_the_path():
    base = response().citations[0]
    repeated = [
        base.model_copy(update={"section": "Deployment > Steps"}),
        base.model_copy(update={"marker": 2, "chunk_id": "c2", "section": "Deployment > Steps"}),
    ]
    table = demo.citations_table(response(citations=repeated))
    assert "<td>Steps (part 1)</td>" in table
    assert "<td>Steps (part 2)</td>" in table


def test_show_displays_answer_citations_domains_and_timing(shown):
    demo.show(response())
    texts = [getattr(item, "data", "") for item in shown]
    assert texts[0] == "**Answer**"
    assert texts[1] == "Deploy with the pipeline [1]."
    assert any("<table>" in t and "TECH-DEP-001" in t for t in texts)
    assert any("<table>" in t and "timeout" in t for t in texts)
    assert texts[-1] == "*total 1300 ms; agents summed 1900 ms*"


def test_show_leaves_out_empty_sections(shown):
    demo.show(response(citations=[], domains=[], answer="Out of scope."))
    texts = [getattr(item, "data", "") for item in shown]
    assert texts[:2] == ["**Answer**", "Out of scope."]
    assert not any("<table>" in getattr(item, "data", "") for item in shown)


def test_show_debug_displays_classification_and_signals(shown):
    demo.show_debug(response(debug={"classification": {"a": 1}, "signals": {"technical": {}}}))
    blocks = [item.data for item in shown if "```json" in getattr(item, "data", "")]
    assert [json.loads(b.removeprefix("```json\n").removesuffix("\n```")) for b in blocks] == [
        {"a": 1},
        {"technical": {}},
    ]


def test_show_debug_without_debug_data_explains_what_to_do():
    with pytest.raises(ValueError, match="debug=True"):
        demo.show_debug(response())


def test_the_architecture_is_a_mermaid_block_with_every_node():
    graph = Harness(classification((Domain.TECHNICAL, "q"))).orchestrator.graph
    text = demo.architecture_markdown(graph)
    assert text.startswith("```mermaid\n")
    assert text.endswith("\n```")
    assert "technical_agent" in text


def test_the_assignment_questions_are_the_three_from_the_task():
    assert len(demo.ASSIGNMENT_QUESTIONS) == 3


def test_confidence_conflict_and_escalation_tables_render_the_assessment(shown):
    r = response(
        confidence=ConfidenceOut(
            score=0.3,
            level="low",
            per_domain={
                "compliance": DomainConfidenceOut(
                    score=0.3, level="low", reasons=["<b>"], self_assessment="none", capped=True
                )
            },
        ),
        conflicts=[
            ConflictOut(
                topic="t",
                resolved=True,
                winner_markers=[1],
                other_markers=[2],
                reason="newer",
                policy_conflict=True,
            )
        ],
        escalation=EscalationOut(
            required=True,
            items=[
                EscalationItem(
                    domain="compliance",
                    reason="low_confidence",
                    sub_query="q",
                    suggested_contact="Compliance office",
                )
            ],
        ),
    )
    assert "&lt;b&gt;" in demo.confidence_table(r)
    assert "overall" in demo.confidence_table(r)
    assert "agent&#x27;s judgement" in demo.confidence_table(r)
    assert "<td>none</td>" in demo.confidence_table(r)
    assert "[1]" in demo.conflicts_table(r)
    assert "(not recorded)" in demo.escalation_table(r)
    demo.show(r)
    texts = [getattr(item, "data", "") for item in shown]
    assert "**Confidence**" in texts
    assert "**Conflicts**" in texts
    assert "**Escalation**" in texts


def test_the_document_weights_table_lists_every_document_version_with_a_default_of_one():
    old, new = DocumentKey("CMP-RET-002", 1), DocumentKey("BIZ-BUD-001", 2)
    table = demo.document_weights_table({old: 0.8}, {old: 0.64, new: 0.9})
    assert "<td>CMP-RET-002 v1</td><td>0.80</td><td>0.64</td>" in table
    assert "<td>BIZ-BUD-001 v2</td><td>1.00</td><td>0.90</td>" in table


def test_the_weights_table_compares_before_and_after():
    table = demo.weights_table({"technical": 1.0}, {"technical": 0.8, "business": 1.0})
    assert "0.800" in table
    assert table.count("<tr>") == 3  # header and two domains


def guarded_response(*, debug: bool = True) -> QueryResponse:
    """A hotfix answer: the classifier chose compliance, the guard added technical."""
    domains = [
        DomainStatus(domain="compliance", sub_query="Who approves a hotfix?", status="answered"),
        DomainStatus(
            domain="technical",
            sub_query="How many reviewers do I need for a hotfix to production?",
            status="answered",
            secondary=True,
        ),
    ]
    guard = {
        "secondary_domains": [
            {"domain": "technical", "similarity": 0.6234, "doc_id": "TECH-WIKI-001"}
        ]
    }
    return response(domains=domains, debug={"classification": guard} if debug else None)


def test_the_routing_table_says_who_chose_each_domain_and_what_triggered_the_guard():
    rows = demo.routing_rows(guarded_response())
    assert rows == [
        ("compliance", "classifier", "-", "Who approves a hotfix?"),
        (
            "technical",
            "routing guard",
            "TECH-WIKI-001 (0.62)",
            "How many reviewers do I need for a hotfix to production?",
        ),
    ]
    table = demo.routing_table(guarded_response(), 0.5)
    assert "guard bar 0.50" in table
    assert "<td>technical</td><td>routing guard</td><td>TECH-WIKI-001 (0.62)</td>" in table


def test_the_routing_table_works_without_debug_data_and_without_a_guard_domain():
    rows = demo.routing_rows(guarded_response(debug=False))
    assert rows[1][2] == "added by the guard"
    plain = response(domains=[DomainStatus(domain="technical", sub_query="q", status="answered")])
    assert demo.routing_rows(plain) == [("technical", "classifier", "-", "q")]


def test_the_domains_table_marks_a_domain_the_guard_added():
    table = demo.domains_table(guarded_response())
    assert "<td>technical (secondary)</td>" in table
    assert "<td>compliance</td>" in table


def test_the_comparison_marks_the_domains_the_routing_guard_added():
    before, after = asked_twice()
    rows = {n: (a, b) for n, a, b in demo.comparison_rows(before, guarded_response())}
    assert rows["routed to"][1] == "compliance (answered), technical (answered, secondary)"
    plain = {n: (a, b) for n, a, b in demo.comparison_rows(before, after)}
    assert "secondary" not in plain["routed to"][1]


def test_a_marker_is_found_by_the_document_it_cites():
    first = response()
    assert demo.marker_of(first, "TECH-DEP-001") == 1
    with pytest.raises(ValueError, match=r"does not cite BIZ-BUD-001; it cites \['TECH-DEP-001'\]"):
        demo.marker_of(first, "BIZ-BUD-001")


def cited(marker: int, doc_id: str, domain: str) -> CitationOut:
    return CitationOut(
        marker=marker,
        chunk_id=f"c{marker}",
        doc_id=doc_id,
        version=1,
        title="T",
        section="S",
        domain=domain,
        snippet="s",
    )


def conf(score: float, level: str) -> DomainConfidenceOut:
    return DomainConfidenceOut(score=score, level=level)


def asked_twice() -> tuple[QueryResponse, QueryResponse]:
    """The same question before learning (technical only, a conflict) and after (two domains)."""
    before = response(
        answer="One reviewer is enough [1].\nSee the wiki.",
        citations=[cited(1, "TECH-WIKI-001", "technical")],
        domains=[DomainStatus(domain="technical", sub_query="q", status="answered")],
        confidence=ConfidenceOut(
            score=0.8, level="high", per_domain={"technical": conf(0.8, "high")}
        ),
    )
    after = response(
        answer="Two approvals are required [1].\nSee the wiki.",
        citations=[cited(1, "SEC-POL-009", "compliance"), cited(2, "TECH-WIKI-001", "technical")],
        domains=[
            DomainStatus(domain="compliance", sub_query="q", status="answered"),
            DomainStatus(domain="technical", sub_query="q", status="answered"),
        ],
        confidence=ConfidenceOut(
            score=0.4,
            level="medium",
            per_domain={"compliance": conf(0.9, "high"), "technical": conf(0.4, "medium")},
        ),
        conflicts=[
            ConflictOut(
                topic="approvals",
                resolved=True,
                winner_markers=[1],
                other_markers=[2],
                reason="official policy outranks a wiki page",
                policy_conflict=False,
            )
        ],
        escalation=EscalationOut(
            required=True,
            items=[
                EscalationItem(
                    domain="technical",
                    reason="low_confidence",
                    sub_query="q",
                    suggested_contact="c",
                )
            ],
        ),
    )
    return before, after


def test_the_comparison_lists_routing_conflict_winner_documents_confidence_and_escalation():
    rows = {name: (a, b) for name, a, b in demo.comparison_rows(*asked_twice())}
    assert rows["routed to"] == (
        "technical (answered)",
        "compliance (answered), technical (answered)",
    )
    assert rows["conflict found"] == ("no", "yes (1)")
    assert rows["winner"] == ("-", "SEC-POL-009 wins (official policy outranks a wiki page)")
    assert rows["cited documents"] == ("TECH-WIKI-001", "SEC-POL-009, TECH-WIKI-001")
    assert rows["confidence"] == ("high 0.80", "medium 0.40")
    assert rows["confidence of technical"] == ("high 0.80", "medium 0.40")
    assert rows["confidence of compliance"] == ("-", "high 0.90")  # not asked before
    assert rows["escalated"] == ("no", "technical: low_confidence")


def test_an_unresolved_conflict_names_no_winner_and_an_empty_answer_has_no_confidence():
    before, after = asked_twice()
    unresolved = after.conflicts[0].model_copy(update={"resolved": False, "winner_markers": []})
    rows = {
        n: b
        for n, _, b in demo.comparison_rows(
            before, after.model_copy(update={"conflicts": [unresolved]})
        )
    }
    assert rows["winner"].startswith("unresolved (")
    empty = demo.comparison_rows(before, response(citations=[], domains=[]))
    assert dict((n, b) for n, _, b in empty)["confidence"] == "-"


def test_the_comparison_table_has_a_row_per_fact(shown):
    before, after = asked_twice()
    table = demo.comparison_table(before, after)
    assert "<th>before</th><th>after</th>" in table
    assert table.count("<tr>") == len(demo.comparison_rows(before, after)) + 1
    demo.show_comparison(before, after)
    assert len(shown) == 1  # the table only
    demo.show_comparison(before, after, answer=True)
    assert len(shown) == 4  # the table, a heading and the diff


def test_the_answer_diff_shows_only_the_changed_lines():
    before, after = asked_twice()
    diff = demo.answer_diff(before, after)
    assert diff == "```diff\n-One reviewer is enough [1].\n+Two approvals are required [1].\n```"
    assert "the answer text is the same" in demo.answer_diff(before, before)


def run_of(*domains: tuple[str, str, bool], level: str | None = "medium", ms: int = 900):
    """A response whose domains are ``(name, status, added by the guard)``."""
    statuses = [
        DomainStatus(domain=d, sub_query="q", status=st, secondary=secondary)
        for d, st, secondary in domains
    ]
    confidence = ConfidenceOut(level=level, score=0.7) if level else ConfidenceOut()
    return response(domains=statuses, total_ms=ms, confidence=confidence)


FIVE_RUNS = [
    run_of(("technical", "answered", False), ("compliance", "answered", False), ms=1000),
    run_of(("technical", "answered", False), ("compliance", "answered", False), ms=1200),
    run_of(("technical", "answered", False), ("compliance", "no_evidence", True), level="low"),
    run_of(("technical", "answered", False), level=None, ms=700),
    run_of(("compliance", "error", False), ("technical", "answered", True), ms=800),
]


def test_every_run_of_one_question_is_a_row_with_the_routing_and_the_outcome():
    rows = demo.routing_run_rows(FIVE_RUNS)
    assert rows[0] == (
        1, "compliance, technical", "-", "compliance: answered, technical: answered", "medium", 1000
    )  # fmt: skip
    assert rows[2][1:5] == (
        "technical", "compliance", "compliance: no_evidence, technical: answered", "low"
    )  # fmt: skip
    assert rows[3][4] == "-"  # no confidence level
    assert rows[4][1:3] == ("compliance", "technical")  # the guard added technical


def test_the_spread_counts_what_the_classifier_chose_not_what_the_guard_added():
    assert demo.routing_spread(FIVE_RUNS) == {
        "compliance + technical": 2, "technical": 2, "compliance": 1,
    }  # fmt: skip
    assert demo.routing_spread_text(FIVE_RUNS) == (
        "The classifier chose compliance + technical in 2 of 5 runs; "
        "technical in 2 of 5 runs; compliance in 1 of 5 runs."
    )
    assert demo.routing_spread([]) == {}


def monitoring_report() -> MetricsReport:
    return MetricsReport(
        since="2026-12-10T14:00:00+00:00",
        queries=8,
        answered_rate=0.875,
        classification_fallback_rate=0.125,
        fallback_model_rate=0.0,
        latency_p50_ms=3000,
        latency_p95_ms=9000,
        domains={
            "technical": DomainMetrics(
                routed=8, answered_rate=0.75, no_evidence_rate=0.125, error_rate=0.125
            ),
            "business": DomainMetrics(),
        },
    )


def test_the_monitoring_rows_name_what_each_rate_counts():
    rows = dict(demo.monitoring_rows(monitoring_report()))
    assert rows["queries logged"] == "8"
    assert rows["query success rate"].startswith("88% (in-scope queries")
    assert rows["classifier failure rate"].startswith("12% (queries sent to every domain")
    assert rows["fallback model rate"].startswith("0% (queries where the fallback model")
    assert rows["latency p50 / p95"] == "3000 / 9000 ms"


def test_the_domain_counts_turn_the_shares_back_into_runs():
    assert demo.domain_count_rows(monitoring_report()) == [
        ("business", 0, 0, 0, 0, 0),
        ("technical", 8, 6, 1, 1, 0),
    ]


def test_the_monitoring_display_has_the_runs_the_spread_and_the_numbers(shown):
    demo.show_monitoring(FIVE_RUNS, monitoring_report())
    text = " ".join(str(getattr(item, "data", item)) for item in shown)
    assert text.count("<tr>") == (1 + 5) + (1 + 5) + (1 + 2)
    assert "The classifier chose" in text
    assert "since `2026-12-10T14:00:00+00:00`" in text
    assert "query success rate" in text


def test_the_review_shows_flagged_documents_and_comments(shown):
    report = MetricsReport(
        since="all",
        flagged_documents=[
            FlaggedDocument(doc_id="BIZ-BUD-001", version=1, domain="business", incorrect=3)
        ],
        document_weights=[DocumentWeight(doc_id="BIZ-BUD-001", version=1, weight=0.41)],
        comments=[
            FeedbackComment(query_id="q", rating="down", query="travel?", comment="<b>old</b>")
        ],
    )
    demo.show_review(report)
    text = " ".join(str(getattr(item, "data", item)) for item in shown)
    assert "BIZ-BUD-001" in text
    assert "0.41" in text  # the document the system now trusts less
    assert "&lt;b&gt;old&lt;/b&gt;" in text  # a user's text is escaped, never rendered as HTML


async def test_the_demo_document_is_reset_to_one_version_and_can_be_changed():
    service = KnowledgeBaseService(InMemoryVectorStore())
    first = await demo.reset_demo_document(service)
    assert (first.outcome, first.version) == ("created", 1)
    changed = await service.upsert(demo.DEMO_DOCUMENT_V2, source="notebook")
    assert (changed.outcome, changed.version, changed.retired_versions) == ("new_version", 2, [1])
    again = await demo.reset_demo_document(service)  # the notebook can run twice
    assert (again.outcome, again.version) == ("created", 1)
    assert [v.version for v in await service.get(demo.DEMO_DOC_ID)] == [1]


# ---- helpers that only use static-friendly output ----------------------------------------


def test_json_is_shown_as_a_sorted_code_block_not_as_a_widget(shown):
    demo.show_json({"b": 1, "a": {"c": [1, 2]}})
    assert len(shown) == 1
    text = shown[0].data
    assert text.startswith('```json\n{\n  "a"')
    assert text.endswith("\n```")
    assert type(shown[0]).__name__ == "Markdown"


def test_chunks_are_shown_with_their_ranks_and_dashes_for_missing_ones(shown):
    one = make_chunk("TECH-DEP-001", "text", section="Steps", similarity=None)
    two = one.model_copy(update={"dense_rank": 2, "keyword_rank": 1, "score": 0.0328})
    demo.show_chunks([one, two], "technical")
    html_text = shown[1].data
    assert "<td>-</td><td>-</td><td>0.0300</td><td>-</td>" in html_text
    assert "<td>2</td><td>1</td><td>0.0328</td>" in html_text
    assert shown[0].data == "**technical**"


def test_long_text_and_long_lists_are_cut_and_the_cut_is_marked():
    data = {
        "text": "x" * 200,
        "short": "ok",
        "n": 3,
        "items": [1, 2, 3, 4],
        "nested": [{"t": "y" * 161}],
    }
    out = demo.trimmed(data, chars=160, items=2)
    assert out == {
        "text": "x" * 160 + "... (+40 chars)",
        "short": "ok",
        "n": 3,
        "items": [1, 2, "... (+2 more)"],
        "nested": [{"t": "y" * 160 + "... (+1 chars)"}],
    }
    assert data["items"] == [1, 2, 3, 4]  # the input is not changed


def test_a_long_domain_answer_is_shown_trimmed(shown):
    claim = Claim(claim_id="technical:0", text="t" * 300, citations=[])
    demo.show_protocol(
        DomainAnswer(
            domain="technical",
            sub_query="q",
            status="answered",
            answer="a" * 500,
            claims=[claim, claim, claim],
        )
    )
    text = shown[0].data
    assert "a" * 160 + "... (+340 chars)" in text
    assert "a" * 161 not in text
    assert "... (+1 more)" in text
    assert len(text) < 1500


def test_a_domain_answer_is_shown_as_json(shown):
    demo.show_protocol(
        DomainAnswer(domain="technical", sub_query="q", status="no_evidence", answer="")
    )
    assert '"status": "no_evidence"' in shown[0].data


def test_the_architecture_falls_back_to_text_when_no_picture_can_be_drawn(shown, monkeypatch):
    graph = Harness(classification((Domain.TECHNICAL, "q"))).orchestrator.graph

    class Offline:
        def draw_mermaid_png(self):
            raise OSError("no network")

        def draw_mermaid(self):
            return "graph TD;"

    class FakeGraph:
        def get_graph(self):
            return Offline()

    del graph
    demo.show_architecture(cast("Any", FakeGraph()))
    assert shown[0].data == "```mermaid\ngraph TD;\n```"


def test_the_architecture_shows_the_picture_when_one_can_be_drawn(shown):
    class Online:
        def draw_mermaid_png(self):
            return b"\x89PNG"

    class FakeGraph:
        def get_graph(self):
            return Online()

    demo.show_architecture(cast("Any", FakeGraph()))
    assert type(shown[0]).__name__ == "Image"
    assert len(shown) == 1


def test_without_a_picture_request_only_text_is_shown(shown):
    class NeverDrawn:
        def get_graph(self):
            class G:
                def draw_mermaid_png(self):
                    raise AssertionError("must not be called")

                def draw_mermaid(self):
                    return "graph TD;"

            return G()

    demo.show_architecture(cast("Any", NeverDrawn()), picture=False)
    assert shown[0].data.startswith("```mermaid")


async def test_a_marker_is_traced_to_its_chunk_and_document(shown):
    memory = InMemoryVectorStore()
    service = KnowledgeBaseService(memory)
    await service.upsert(demo.DEMO_DOCUMENT_V1, source="notebook")
    chunk = (await memory.search(Domain.TECHNICAL, "buffer"))[0]
    cited = (
        response().citations[0].model_copy(update={"chunk_id": str(chunk.chunk_id), "marker": 1})
    )
    await demo.trace_marker(service, response(citations=[cited]), 1)
    text = shown[0].data
    assert "**TECH-DEMO-001** version 1 (active)" in text
    assert "On-disk buffer" in text or "on-disk buffer" in text


async def test_tracing_a_marker_the_answer_does_not_have_is_an_error():
    service = KnowledgeBaseService(InMemoryVectorStore())
    with pytest.raises(ValueError, match=r"no citation \[9\]"):
        await demo.trace_marker(service, response(), 9)


def test_quiet_logs_silences_every_level_below_critical():
    logging.disable(logging.NOTSET)
    try:
        demo.quiet_logs()
        assert logging.root.manager.disable == logging.ERROR
    finally:
        logging.disable(logging.NOTSET)
