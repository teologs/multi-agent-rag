"""Test environment: fixed fake settings so tests never depend on a developer's .env."""

import os
from collections.abc import Iterator

import pytest

from rag_system.config import get_settings

os.environ["OPENAI_API_KEY"] = "sk-test"
os.environ["LLM_PRIMARY_MODEL"] = "primary-model"
os.environ["LLM_FALLBACK_MODEL"] = "fallback-model"
os.environ["POSTGRES_DSN"] = "postgresql://rag:rag@localhost:5433/rag"
for name in ("LLM_SECONDARY_PROVIDER", "LLM_SECONDARY_MODEL", "LLM_SECONDARY_API_KEY"):
    os.environ.pop(name, None)


@pytest.fixture(autouse=True)
def _fresh_settings() -> Iterator[None]:
    """``get_settings`` is cached; clear it so a test that edits the environment sees its change."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
