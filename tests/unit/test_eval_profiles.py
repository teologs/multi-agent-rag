"""Profiles: validation against the settings, the allow-list, fingerprints and the real file."""

import pytest

from rag_system.config import Settings
from rag_system.errors import ConfigurationError
from rag_system.evaluation.profiles import (
    PROFILES_FILE,
    apply_overrides,
    fingerprint_of,
    load_profile,
    read_profiles,
    settings_for_profile,
)
from rag_system.pipeline import PRESETS


def base() -> Settings:
    return Settings(
        openai_api_key="sk-x",
        llm_primary_model="primary",
        llm_fallback_model="fallback",
        llm_reasoning_effort="low",
        conf_high=0.8,
    )


def test_an_empty_profile_equals_the_base():
    profile = apply_overrides("empty", {}, base())
    assert profile.settings.model_dump() == base().model_dump()


def test_overrides_replace_the_base_values_and_nothing_else():
    profile = apply_overrides(
        "p",
        {"llm_primary_model": "other", "llm_reasoning_effort": None,
         "llm_reasoning_effort_by_role": {"grader": "low"}},
        base(),
    )  # fmt: skip
    assert profile.settings.llm_primary_model == "other"
    assert profile.settings.llm_reasoning_effort is None
    assert profile.settings.reasoning_effort_for("grader") == "low"  # type: ignore[arg-type]
    assert profile.settings.conf_high == 0.8
    assert profile.settings.llm_fallback_model == "fallback"


def test_an_unknown_key_names_the_closest_valid_one():
    with pytest.raises(ConfigurationError, match="did you mean llm_primary_model"):
        apply_overrides("p", {"llm_primary_modle": "x"}, base())


@pytest.mark.parametrize(
    "key", ["openai_api_key", "postgres_dsn", "db_pool_max_size", "agent_timeout_s"]
)
def test_secrets_the_database_and_timeouts_cannot_be_overridden(key):
    with pytest.raises(ConfigurationError, match="may not be overridden"):
        apply_overrides("p", {key: "x"}, base())


def test_an_invalid_value_fails_before_any_call():
    with pytest.raises(ConfigurationError, match="invalid settings"):
        apply_overrides("p", {"llm_reasoning_effort": "extreme"}, base())
    with pytest.raises(ConfigurationError, match="invalid settings"):
        apply_overrides("p", {"conf_high": 0.2}, base())  # below conf_low


def test_a_profile_can_select_the_rag_preset():
    profile = apply_overrides("p", {"pipeline_preset": "rerank"}, base())
    assert profile.settings.pipeline_preset == "rerank"


def test_an_unknown_rag_preset_fails_and_lists_the_valid_ones():
    with pytest.raises(ConfigurationError, match=r"unknown preset 'x'.*naive_2step.*graded"):
        apply_overrides("p", {"pipeline_preset": "x"}, base())


def test_the_fingerprint_is_stable_and_independent_of_key_order():
    a = fingerprint_of({"conf_high": 0.9, "llm_primary_model": "m"})
    b = fingerprint_of({"llm_primary_model": "m", "conf_high": 0.9})
    assert a == b
    assert len(a) == 12
    assert a != fingerprint_of({"conf_high": 0.9, "llm_primary_model": "n"})


def test_an_unknown_profile_lists_the_valid_names(tmp_path):
    path = tmp_path / "p.yaml"
    path.write_text("one: {}\ntwo: null\n")
    with pytest.raises(ConfigurationError, match="valid profiles: one, two"):
        load_profile("three", base(), path)
    assert load_profile("two", base(), path).overrides == {}


def test_a_profile_file_that_is_not_a_mapping_is_an_error(tmp_path):
    path = tmp_path / "p.yaml"
    path.write_text("- a\n- b\n")
    with pytest.raises(ConfigurationError):
        read_profiles(path)


def test_the_shipped_profiles_all_validate_and_differ():
    names = sorted(read_profiles())
    assert {"default", "a-current-old", "b-nano", "d-mini"} <= set(names)
    profiles = [load_profile(n, base()) for n in names]
    assert len({p.fingerprint for p in profiles}) == len(profiles)
    default = load_profile("default", base()).settings
    assert (default.llm_primary_model, default.llm_classifier_model) == (
        "gpt-5.4-nano",
        "gpt-5.4-mini",
    )
    assert PROFILES_FILE.is_file()


def test_scripts_get_the_environments_settings_or_the_profile_on_top():
    assert settings_for_profile(None).llm_primary_model == "primary-model"
    assert settings_for_profile("b-nano").llm_primary_model == "gpt-5.4-nano"
    with pytest.raises(ConfigurationError, match="unknown profile"):
        settings_for_profile("nope")


def test_every_rag_profile_is_the_default_plus_a_known_preset():
    profiles = read_profiles(PROFILES_FILE)
    rag = {name: p for name, p in profiles.items() if name.startswith("rag-")}
    assert {
        "rag-naive",
        "rag-hybrid",
        "rag-graded",
        "rag-merged",
        "rag-rewrite",
        "rag-hyde",
    } <= set(rag)
    assert {"rag-rerank", "rag-full"} <= set(rag)
    for name, overrides in rag.items():
        assert overrides["pipeline_preset"] in PRESETS, name
        shared = {
            k: v
            for k, v in overrides.items()
            if k not in ("pipeline_preset", "llm_reasoning_effort_by_role")
        }
        expected = {
            k: v for k, v in profiles["default"].items() if k != "llm_reasoning_effort_by_role"
        }
        assert shared == expected, name
        load_profile(name, base())


def test_the_default_profile_runs_the_graded_pipeline():
    assert load_profile("default", base()).settings.pipeline_preset == "graded"
