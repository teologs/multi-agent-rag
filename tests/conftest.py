"""Test environment: fixed fake settings so tests never depend on a developer's .env."""

import os

os.environ["OPENAI_API_KEY"] = "sk-test"
os.environ["LLM_PRIMARY_MODEL"] = "primary-model"
os.environ["LLM_FALLBACK_MODEL"] = "fallback-model"
os.environ["POSTGRES_DSN"] = "postgresql://rag:rag@localhost:5433/rag"
for name in ("LLM_SECONDARY_PROVIDER", "LLM_SECONDARY_MODEL", "LLM_SECONDARY_API_KEY"):
    os.environ.pop(name, None)
