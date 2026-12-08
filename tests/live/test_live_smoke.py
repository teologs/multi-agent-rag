"""One real question through the production wiring. Spends tokens: needs REAL_OPENAI_API_KEY.

Run with ``uv run poe test-live`` after ``uv run poe up`` and ``uv run poe seed``. It asserts
structure only (never wording), so it stays valid when the models change.
"""

import os
import re

import pytest
from pydantic import SecretStr

from rag_system import wiring
from rag_system.config import Settings
from tests.conftest import TEST_DSN

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.environ.get("REAL_OPENAI_API_KEY"), reason="set REAL_OPENAI_API_KEY"),
]

QUESTION = "How do I roll back a service after a bad deploy?"


async def test_a_real_question_gets_a_cited_answer():
    settings = Settings(
        _env_file=None,
        openai_api_key=SecretStr(os.environ["REAL_OPENAI_API_KEY"]),
        llm_primary_model=os.environ.get("LLM_PRIMARY_MODEL", "gpt-5.4-nano"),
        llm_fallback_model=os.environ.get("LLM_FALLBACK_MODEL", "gpt-5.4-nano"),
        postgres_dsn=os.environ.get("POSTGRES_DSN", TEST_DSN),
    )
    store = wiring.create_vector_store(settings)
    connections = wiring.create_connections(settings)
    try:
        response = await wiring.create_orchestrator(settings, store, connections).run(QUESTION)
    finally:
        await store.close()
        await connections.close()

    assert response.in_scope
    assert not response.all_agents_failed()
    assert response.citations, "an answered question carries at least one citation"
    markers = {int(m) for m in re.findall(r"\[(\d+)\]", response.answer)}
    assert markers <= {c.marker for c in response.citations}, "every marker has a citation"
    assert response.total_ms > 0
