"""The notebook's display helpers, with fixture responses and a recording ``display``."""

import json
import logging
from typing import Any, cast

import pytest

from rag_system import demo
from rag_system.config import Settings, mask_dsn
from rag_system.knowledge_base import KnowledgeBaseService
from rag_system.models import DocumentRecord, Domain
from rag_system.schemas import (
    ConfidenceOut,
    ConflictOut,
    DomainAnswer,
    DomainConfidenceOut,
    EscalationItem,
    EscalationOut,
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
    assert texts[0] == "Deploy with the pipeline [1]."
    assert any("<table>" in t and "TECH-DEP-001" in t for t in texts)
    assert any("<table>" in t and "timeout" in t for t in texts)
    assert texts[-1] == "*total 1300 ms; agents summed 1900 ms*"


def test_show_leaves_out_empty_sections(shown):
    demo.show(response(citations=[], domains=[], answer="Out of scope."))
    assert next(getattr(item, "data", "") for item in shown) == "Out of scope."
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
            per_domain={"compliance": DomainConfidenceOut(score=0.3, level="low", reasons=["<b>"])},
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
    assert "[1]" in demo.conflicts_table(r)
    assert "(not recorded)" in demo.escalation_table(r)
    demo.show(r)
    texts = [getattr(item, "data", "") for item in shown]
    assert "**Confidence**" in texts
    assert "**Conflicts**" in texts
    assert "**Escalation**" in texts


def test_the_weights_table_compares_before_and_after():
    table = demo.weights_table({"technical": 1.0}, {"technical": 0.8, "business": 1.0})
    assert "0.800" in table
    assert table.count("<tr>") == 3  # header and two domains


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
