"""The routing guard end to end: scripted models, a canned probe, the real graph and assessment."""

import pytest

from rag_system.domains import DOMAINS
from rag_system.models import Domain, ProbeHit
from rag_system.pipeline import PRESETS
from rag_system.query_log import QueryLogger
from rag_system.routing_guard import RoutingGuard, RoutingPolicy
from tests.fakes import CannedProbe, CannedRetriever, InMemoryQueryLog, make_chunk
from tests.flow.cases import ALL_DOMAINS, CHECKS, ROLLBACK, answer, classify, relevant, text
from tests.flow.scripted import FlowHarness, FlowScript

C, T, B = Domain.COMPLIANCE, Domain.TECHNICAL, Domain.BUSINESS
QUESTION = "How many reviewers do I need for a hotfix to production?"
TECH_HIT = {T: ProbeHit(doc_id="TECH-WIKI-001", similarity=0.62)}


def retriever(*, technical: bool = True) -> CannedRetriever:
    return CannedRetriever(
        {
            T: [make_chunk("TECH-WIKI-001", "One reviewer is enough.")] if technical else [],
            C: [make_chunk("SEC-POL-009", "Two approvals are required.")],
        }
    )


def script(technical: bool = True) -> FlowScript:
    """The classifier picks compliance only; technical answers if the guard adds it."""
    return FlowScript(
        classifier=[classify((C, QUESTION))] * 3,
        grader={T: [relevant("c1")] * 3 if technical else [], C: [relevant("c1")] * 3},
        generator={T: [answer(ROLLBACK)] * 3 if technical else [], C: [answer(CHECKS)] * 3},
        synthesizer=[text("Two approvals [1]; one reviewer is claimed elsewhere [2].")] * 3,
    )


def harness(probe: CannedProbe, *, technical: bool = True, bar: float = 0.5, **kwargs):
    guard = RoutingGuard(probe, ALL_DOMAINS, DOMAINS, RoutingPolicy(guard_similarity=bar))
    return FlowHarness(
        script(technical),
        retriever(technical=technical),
        built_domains=ALL_DOMAINS,
        routing_guard=guard,
        **kwargs,
    )


async def test_the_guard_adds_the_missed_domain_and_the_response_marks_it():
    response = await harness(CannedProbe(TECH_HIT)).ask(QUESTION, debug=True)

    marked = {d.domain: d.secondary for d in response.domains}
    assert marked == {"compliance": False, "technical": True}
    assert {d.domain: d.status for d in response.domains} == {
        "compliance": "answered",
        "technical": "answered",
    }
    assert response.debug is not None
    classification = response.debug["classification"]
    assert classification["secondary_domains"] == [
        {"domain": "technical", "similarity": 0.62, "doc_id": "TECH-WIKI-001"}
    ]
    assert sorted(classification["params"]) == ["compliance", "technical"]


async def test_the_secondary_answer_is_trusted_less_and_says_so():
    response = await harness(CannedProbe(TECH_HIT)).ask(QUESTION, debug=True)

    per = response.confidence.per_domain
    assert per["technical"].score == pytest.approx(0.8 * per["compliance"].score)
    assert any("routing guard" in reason for reason in per["technical"].reasons)
    assert not any("routing guard" in reason for reason in per["compliance"].reasons)
    assert response.debug is not None
    assert response.debug["assessment"]["secondary_discounts"] == {"technical": 0.8}


async def test_the_log_records_which_domain_the_guard_added():
    log = InMemoryQueryLog()
    response = await harness(CannedProbe(TECH_HIT), query_logger=QueryLogger(log)).ask(QUESTION)
    domains = log.entries[response.query_id].domains
    assert (domains["technical"].secondary, domains["compliance"].secondary) == (True, False)


async def test_a_secondary_domain_that_finds_nothing_is_dropped_quietly():
    response = await harness(CannedProbe(TECH_HIT), technical=False).ask(QUESTION)

    statuses = {d.domain: (d.status, d.secondary) for d in response.domains}
    assert statuses["technical"] == ("no_evidence", True)  # visible in the domain list
    assert list(response.confidence.per_domain) == ["compliance"]  # but not counted
    assert response.escalation.required is False
    assert response.confidence.level == "high"


@pytest.mark.parametrize("preset", ["naive_2step", "hybrid_2step"])
async def test_the_naive_presets_run_without_the_guard(preset):
    assert PRESETS[preset].routing_guard is False
    probe = CannedProbe(TECH_HIT)
    response = await harness(probe).ask(QUESTION, preset=preset)
    assert probe.calls == []
    assert [d.domain for d in response.domains] == ["compliance"]


async def test_every_other_preset_has_the_guard_on():
    assert {n for n, f in PRESETS.items() if not f.routing_guard} == {"naive_2step", "hybrid_2step"}


async def test_without_a_guard_in_the_deps_the_flag_does_nothing():
    h = FlowHarness(script(), retriever(), built_domains=ALL_DOMAINS)
    response = await h.ask(QUESTION)
    assert [d.domain for d in response.domains] == ["compliance"]


async def test_a_broken_probe_does_not_fail_the_question():
    response = await harness(CannedProbe(fail=True)).ask(QUESTION)
    assert [d.domain for d in response.domains] == ["compliance"]
    assert response.confidence.level == "high"


async def test_a_domain_below_the_bar_is_not_asked():
    probe = CannedProbe({T: ProbeHit(doc_id="TECH-WIKI-001", similarity=0.3)})
    response = await harness(probe).ask(QUESTION)
    assert [d.domain for d in response.domains] == ["compliance"]


async def test_the_guard_node_is_in_the_graph_between_classify_and_the_agents():
    path = await harness(CannedProbe(TECH_HIT)).record_path(QUESTION)
    assert path[:2] == ["classify", "routing_guard"]
    assert "technical_agent/retrieve" in path
    assert "compliance_agent/retrieve" in path
