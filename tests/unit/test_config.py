import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_system.config import PROJECT_ENV_FILE, Settings
from rag_system.models import ModelRole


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


def test_the_confidence_thresholds_default_to_the_calibration_of_the_default_models():
    s = make()
    assert (s.conf_high, s.conf_low) == (0.85, 0.40)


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


def test_no_enabled_domain_is_rejected_at_load(monkeypatch):
    monkeypatch.setenv("ENABLED_DOMAINS", " , ")
    with pytest.raises(ValidationError, match="enabled_domains"):
        make()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("request_timeout_s", 0),
        ("agent_timeout_s", -1),
        ("db_pool_max_size", 0),
        ("db_pool_timeout_s", 0),
        ("db_connect_timeout_s", 0),
        ("db_statement_timeout_ms", 0),
        ("max_query_chars", 0),
        ("embedding_dimensions", 0),
        ("store_retry_after_s", -0.1),
    ],
)
def test_limits_must_be_positive(name, value):
    with pytest.raises(ValidationError, match=name):
        make(**{name: value})


def test_agent_timeout_must_be_below_the_request_timeout():
    with pytest.raises(ValidationError, match="AGENT_TIMEOUT_S"):
        make(agent_timeout_s=60, request_timeout_s=60)
    assert make(agent_timeout_s=59, request_timeout_s=60).agent_timeout_s == 59


def test_the_weight_range_must_be_ordered():
    with pytest.raises(ValidationError, match="LEARNING_WEIGHT_MIN"):
        make(learning_weight_min=0.8, learning_weight_max=0.8)
    assert make(learning_weight_min=0.5, learning_weight_max=0.9).learning_weight_min == 0.5


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("learning_rate_explicit", 1.0),
        ("learning_rate_overall", 0),
        ("learning_target_wrong", -0.1),
        ("learning_target_incorrect", 1.5),
        ("learning_rate_review", 1.0),
        ("learning_review_min_reports", 0),
    ],
)
def test_a_learning_number_out_of_range_is_rejected_at_startup(name, value):
    with pytest.raises(ValidationError, match=name):
        make(**{name: value})


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("routing_guard_similarity", 1.1),
        ("routing_guard_similarity", -0.1),
        ("routing_secondary_weight", 0),
        ("routing_secondary_weight", 1.2),
    ],
)
def test_a_routing_number_out_of_range_is_rejected_at_startup(name, value):
    with pytest.raises(ValidationError, match=name):
        make(**{name: value})


def test_every_setting_is_documented_in_the_env_example():
    example = Path(__file__).resolve().parents[2] / ".env.example"
    documented = set(re.findall(r"^#?\s*([A-Z][A-Z0-9_]+)=", example.read_text(), re.MULTILINE))
    missing = sorted(
        name.upper() for name in Settings.model_fields if name.upper() not in documented
    )
    assert not missing, f"add these settings to .env.example: {missing}"


def test_the_project_env_file_is_found_from_any_working_directory():
    assert Path(__file__).resolve().parents[2] / ".env" == PROJECT_ENV_FILE
    assert Settings.model_config["env_file"] == (PROJECT_ENV_FILE, ".env")


def test_an_env_file_in_the_working_directory_overrides_the_project_one(tmp_path, monkeypatch):
    project_env = tmp_path / "project.env"
    project_env.write_text("LOG_LEVEL=INFO\nLLM_PRIMARY_MODEL=from-project\n")
    (tmp_path / ".env").write_text("LOG_LEVEL=DEBUG\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    monkeypatch.delenv("LLM_PRIMARY_MODEL", raising=False)
    settings = Settings(_env_file=(project_env, ".env"))
    assert settings.log_level == "DEBUG"  # the working directory wins
    assert settings.llm_primary_model == "from-project"  # the project file fills the rest


@pytest.mark.parametrize(
    "env",
    [
        {"CONF_LOW": "0.8", "CONF_HIGH": "0.7"},
        {"CONF_LOW": "0.5", "CONF_HIGH": "0.5"},
        {"CONF_HIGH": "1.5"},
        {"CONF_SIM_LOW": "0.6", "CONF_SIM_HIGH": "0.5"},
        {"CONFLICT_MARGIN": "1"},
    ],
)
def test_inconsistent_confidence_settings_fail_at_load(env):
    with pytest.raises(ValidationError):
        make(**env)


# ---- reasoning effort ------------------------------------------------------------------------


def test_reasoning_effort_is_unset_by_default_so_each_model_keeps_its_own():
    s = make()
    assert s.llm_reasoning_effort is None
    assert s.llm_fallback_reasoning_effort is None
    assert all(s.reasoning_effort_for(role) is None for role in ModelRole)


def test_reasoning_effort_by_role_reads_the_environment_form(monkeypatch):
    monkeypatch.setenv("LLM_REASONING_EFFORT", "low")
    monkeypatch.setenv("LLM_REASONING_EFFORT_BY_ROLE", " grader=minimal , synthesis = medium,")
    s = make()
    assert s.llm_reasoning_effort_by_role == {
        ModelRole.GRADER: "minimal",
        ModelRole.SYNTHESIS: "medium",
    }
    assert s.reasoning_effort_for(ModelRole.GRADER) == "minimal"  # the role's own value wins
    assert s.reasoning_effort_for(ModelRole.CLASSIFIER) == "low"  # the default for every role


@pytest.mark.parametrize("value", ["", "default", " Default "])
def test_an_empty_reasoning_effort_means_the_model_default(monkeypatch, value):
    monkeypatch.setenv("LLM_REASONING_EFFORT", value)
    monkeypatch.setenv("LLM_FALLBACK_REASONING_EFFORT", value)
    s = make()
    assert (s.llm_reasoning_effort, s.llm_fallback_reasoning_effort) == (None, None)


@pytest.mark.parametrize(
    ("by_role", "message"),
    [
        ("grader", "expected role=effort"),
        ("grader=", "expected role=effort"),
        ("=low", "expected role=effort"),
        ("grader=low,grader=high", "given twice"),
        ("judge=low", "llm_reasoning_effort_by_role"),  # not a role
        ("grader=fast", "llm_reasoning_effort_by_role"),  # not an effort
    ],
)
def test_bad_reasoning_effort_by_role_values_are_rejected(monkeypatch, by_role, message):
    monkeypatch.setenv("LLM_REASONING_EFFORT_BY_ROLE", by_role)
    with pytest.raises(ValidationError, match=message):
        make()


def test_an_unknown_reasoning_effort_is_rejected():
    with pytest.raises(ValidationError, match="llm_reasoning_effort"):
        make(llm_reasoning_effort="fast")


def test_routing_and_conflict_roles_can_have_their_own_primary_model():
    s = make(
        llm_primary_model="main",
        llm_classifier_model="small",
        llm_conflict_model="strong",
        llm_review_model="judge",
    )
    assert s.primary_model_for(ModelRole.CLASSIFIER) == "small"
    assert s.primary_model_for(ModelRole.CONFLICT) == "strong"
    assert s.primary_model_for(ModelRole.REVIEW) == "judge"
    assert s.primary_model_for(ModelRole.GRADER) == "main"
    assert make(llm_primary_model="main").primary_model_for(ModelRole.REVIEW) == "main"
    assert make(llm_primary_model="main").primary_model_for(ModelRole.CLASSIFIER) == "main"


def test_printing_the_settings_hides_the_database_password_and_the_keys():
    settings = make(postgres_dsn="postgresql://rag:s3cret-pw@db.example/rag")
    for text in (repr(settings), str(settings)):
        assert "s3cret-pw" not in text
        assert "sk-test" not in text  # the API key set by the test environment
        assert "host=db.example" in text
