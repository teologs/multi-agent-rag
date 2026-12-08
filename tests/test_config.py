import pytest
from pydantic import ValidationError

from rag_system.config import Settings


def make(**env) -> Settings:
    return Settings(_env_file=None, **env)  # ignore the developer's real .env


def test_missing_api_key_raises(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(ValidationError, match="openai_api_key"):
        make()


def test_defaults_and_env_override(monkeypatch):
    assert make().embedding_model == "text-embedding-3-large"
    monkeypatch.setenv("EMBEDDING_MODEL", "other-embeddings")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    s = make()
    assert s.embedding_model == "other-embeddings"
    assert s.log_level == "DEBUG"


def test_classifier_model_and_limits_have_defaults():
    s = make()
    assert s.llm_classifier_model is None
    assert s.max_query_chars == 2000


def test_secret_is_masked():
    s = make()
    assert "sk-test" not in repr(s)
    assert s.openai_api_key.get_secret_value() == "sk-test"
