"""The assignment's example questions, routed through the whole orchestrator (offline).

The classifier's and the language models' answers are scripted; everything else is the
production code on the real corpus (in-memory store, hashing embeddings). What is checked:
every domain a question names is asked, answers from the right documents, and is cited.
The real classifier's routing quality is measured separately with ``uv run poe eval-routing``.
"""

from pathlib import Path

import pytest

from rag_system.ingestion import ingest_directory
from rag_system.models import Domain
from tests.fakes import InMemoryVectorStore
from tests.flow.cases import answer, classify, relevant, text
from tests.flow.scripted import FlowHarness, FlowScript

T, B, C = Domain.TECHNICAL, Domain.BUSINESS, Domain.COMPLIANCE
DATA = Path(__file__).resolve().parent.parent / "data"

# (question, sub-question per domain, the document each domain must cite, scripted synthesis)
SCENARIOS = [
    (
        "What's the process for deploying a new microservice and "
        "what compliance checks are needed?",
        {
            T: "What is the process for deploying a new microservice?",
            C: "What compliance checks are required before deploying a new microservice?",
        },
        {T: "TECH-DEP-001", C: "SEC-POL-001"},
        "Deploy through the pipeline [2] and pass the compliance gate first [1].",
    ),
    (
        "How do I troubleshoot API performance issues while following our security policies?",
        {
            T: "How do I troubleshoot API performance issues?",
            C: "Which security policies apply while troubleshooting an API in production?",
        },
        {T: "TECH-API-001", C: "SEC-POL-003"},
        "Follow the troubleshooting guide [2] under the API security standard [1].",
    ),
    (
        "What business approvals are required for implementing a new data processing workflow?",
        {B: "Which business owner approvals does a new data processing workflow need?"},
        {B: "BIZ-DATA-001"},
        "The business owner must sign off first [1].",
    ),
]


@pytest.fixture(scope="module")
async def store() -> InMemoryVectorStore:
    memory = InMemoryVectorStore()
    await ingest_directory(memory, DATA)
    return memory


@pytest.mark.parametrize(("question", "routes", "cited_docs", "synthesis"), SCENARIOS)
async def test_every_named_domain_answers_with_its_own_citations(
    store, question, routes, cited_docs, synthesis
):
    script = FlowScript(
        classifier=[classify(*routes.items())],
        grader={d: [relevant("c1")] for d in routes},
        generator={d: [answer((f"A {d.value} fact.", ["c1"]))] for d in routes},
        synthesizer=[text(synthesis)],
    )
    harness = FlowHarness(script, store, built_domains=(T, B, C))
    response = await harness.ask(question)

    assert {d.domain: d.status for d in response.domains} == {
        d.value: "answered" for d in routes
    }, "every named domain answers; none is unavailable"
    assert all(d.citations_used > 0 for d in response.domains)
    assert {c.domain: c.doc_id for c in response.citations} == {
        d.value: doc for d, doc in cited_docs.items()
    }
    assert all(d.sub_query == routes[Domain(d.domain)] for d in response.domains)
    assert not response.all_agents_failed()
