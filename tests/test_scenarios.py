"""The assignment's example questions, routed through the whole orchestrator (offline).

The classifier's answers are scripted here: what is checked is that each scenario reaches the
right agents and that domains without an agent are reported honestly. The real classifier's
routing quality is measured separately with ``uv run poe eval-routing``.
"""

import pytest

from rag_system.models import Domain
from tests.unit.test_orchestrator import Harness, classification

T, B, C = Domain.TECHNICAL, Domain.BUSINESS, Domain.COMPLIANCE

SCENARIOS = [
    (
        "What's the process for deploying a new microservice and "
        "what compliance checks are needed?",
        [
            (T, "What is the process for deploying a new microservice?"),
            (C, "Which compliance checks apply?"),
        ],
        {"technical": "answered", "compliance": "unavailable"},
    ),
    (
        "How do I troubleshoot API performance issues while following our security policies?",
        [
            (T, "How do I troubleshoot API performance issues?"),
            (C, "Which security policies apply?"),
        ],
        {"technical": "answered", "compliance": "unavailable"},
    ),
    (
        "What business approvals are required for implementing a new data processing workflow?",
        [(B, "Which approvals does a new data processing workflow need?")],
        {"business": "unavailable"},
    ),
]


@pytest.mark.parametrize(("question", "routes", "expected"), SCENARIOS)
async def test_assignment_scenario(question, routes, expected):
    h = Harness(classification(*routes))
    response = await h.ask(question)
    assert {d.domain: d.status for d in response.domains} == expected
    assert len(h.agent_calls) == (1 if "technical" in expected else 0)
    if "technical" in expected:
        assert h.agent_calls[0][0] == routes[0][1], "the agent receives its own sub-question"
        assert response.citations, "the answered part is cited"
