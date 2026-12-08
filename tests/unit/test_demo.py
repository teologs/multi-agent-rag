"""The notebook's display helpers, with fixture responses and a recording ``display``."""

import pytest

from rag_system import demo
from rag_system.config import Settings
from rag_system.models import DocumentRecord, Domain
from tests.fakes import InMemoryVectorStore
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
    masked = demo.mask_dsn(dsn)
    assert "hunter2" not in masked
    assert "password=***" in masked


def test_a_dsn_without_a_password_keeps_its_parts():
    assert demo.mask_dsn("postgresql://localhost/rag") == "dbname=rag host=localhost"


def test_an_unparseable_dsn_is_hidden_completely():
    assert "hunter2" not in demo.mask_dsn("password=hunter2 = = broken")


# ---- rendering ------------------------------------------------------------------------


def test_the_tables_escape_html_and_show_dashes_for_missing_latency():
    r = response()
    r.domains[0].sub_query = "<script>x</script>"
    html_text = demo.domains_table(r)
    assert "&lt;script&gt;" in html_text
    assert "<script>" not in html_text
    assert "<td>-</td>" in html_text  # the unavailable domain has no latency
    assert "TECH-DEP-001: Deployment" in demo.citations_table(r)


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
    assert [getattr(item, "data", None) for item in shown if hasattr(item, "data")][1::2] == [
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
