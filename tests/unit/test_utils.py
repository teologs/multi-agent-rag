"""Tracing configuration: what reaches the environment, and what never does."""

import logging
import os

import pytest
from pydantic import SecretStr

from rag_system.config import Settings
from rag_system.utils import configure_tracing

TRACING_VARIABLES = ("LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT")


@pytest.fixture(autouse=True)
def clean_tracing_environment(monkeypatch):
    for name in TRACING_VARIABLES:
        # set then delete: monkeypatch then also removes what the test itself puts there
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


def settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


def test_the_settings_reach_the_environment_when_tracing_is_on():
    configure = settings(
        langsmith_tracing=True, langsmith_api_key=SecretStr("ls-key"), langsmith_project="demo"
    )
    assert configure_tracing(configure) is True
    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGSMITH_API_KEY"] == "ls-key"
    assert os.environ["LANGSMITH_PROJECT"] == "demo"


def test_nothing_is_set_when_tracing_is_off():
    assert configure_tracing(settings(langsmith_api_key=SecretStr("ls-key"))) is False
    assert not [name for name in TRACING_VARIABLES if name in os.environ]


def test_nothing_is_set_when_there_is_no_key():
    assert configure_tracing(settings(langsmith_tracing=True)) is False
    assert not [name for name in TRACING_VARIABLES if name in os.environ]


def test_a_variable_that_is_already_set_wins(monkeypatch):
    monkeypatch.setenv("LANGSMITH_PROJECT", "from-the-shell")
    configure_tracing(
        settings(
            langsmith_tracing=True,
            langsmith_api_key=SecretStr("ls-key"),
            langsmith_project="from-env-file",
        )
    )
    assert os.environ["LANGSMITH_PROJECT"] == "from-the-shell"


def test_a_missing_project_sets_no_project_variable():
    configure_tracing(settings(langsmith_tracing=True, langsmith_api_key=SecretStr("ls-key")))
    assert "LANGSMITH_PROJECT" not in os.environ


def test_the_key_is_never_logged(caplog):
    caplog.set_level(logging.DEBUG)
    configure_tracing(settings(langsmith_tracing=True, langsmith_api_key=SecretStr("ls-secret")))
    assert "ls-secret" not in caplog.text
    assert "LangSmith tracing is on" in caplog.text


def test_the_langsmith_values_are_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "ls-key")
    loaded = settings()
    assert loaded.langsmith_tracing is True
    assert loaded.langsmith_api_key == SecretStr("ls-key")
