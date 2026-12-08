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


def test_domain_lists_default_to_all_enabled_and_no_faults():
    s = make()
    assert [d.value for d in s.enabled_domains] == ["technical", "business", "compliance"]
    assert s.fault_injection_domains == []
    assert s.agent_timeout_s == 30
    assert s.app_env == "dev"


def test_domain_lists_accept_comma_separated_environment_values(monkeypatch):
    monkeypatch.setenv("ENABLED_DOMAINS", "technical, compliance")
    monkeypatch.setenv("FAULT_INJECTION_DOMAINS", "")
    s = make()
    assert [d.value for d in s.enabled_domains] == ["technical", "compliance"]
    assert s.fault_injection_domains == []


def test_an_unknown_domain_or_environment_is_rejected(monkeypatch):
    monkeypatch.setenv("ENABLED_DOMAINS", "technical,finance")
    with pytest.raises(ValidationError, match="enabled_domains"):
        make()
    monkeypatch.delenv("ENABLED_DOMAINS")
    with pytest.raises(ValidationError, match="app_env"):
        make(app_env="staging")


def test_pool_defaults_fit_three_agents_per_request():
    s = make()
    assert s.db_pool_max_size == 12 >= 2 * 3  # two connections per agent, three agents
    assert s.db_pool_timeout_s == 10
