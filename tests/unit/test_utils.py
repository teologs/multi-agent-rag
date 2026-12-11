"""Logging and tracing configuration: the formats, and what never reaches the output."""

import json
import logging
import os
from typing import Any

import psycopg
import pytest
from pydantic import SecretStr

from rag_system.config import Settings
from rag_system.errors import EmbeddingUnavailable, KnowledgeBaseUnavailable
from rag_system.utils import (
    JsonFormatter,
    RedactingFormatter,
    configure_logging,
    configure_tracing,
    log_contained_failure,
)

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


def formatted(message: str, *args: object, exc: Exception | None = None) -> str:
    record = logging.LogRecord(
        "x", logging.ERROR, __file__, 1, message, args, (type(exc), exc, None) if exc else None
    )
    record.query_id = "q"
    return RedactingFormatter("%(message)s").format(record)


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        (
            "Incorrect API key provided: sk-wrong. You can",
            "Incorrect API key provided: sk-***. You can",
        ),
        ("key sk-proj-abcDEF_123-xyz used", "key sk-*** used"),
        ("masked sk-proj-********abcd", "masked sk-***"),
        ("masked sk-proj-****...abcd end", "masked sk-*** end"),
        (
            "connect postgresql://rag:s3cret@db:5432/rag failed",
            "connect postgresql://rag:***@db:5432/rag failed",
        ),
        ("a risk-based task-list sk", "a risk-based task-list sk"),  # nothing to mask
    ],
)
def test_secrets_are_masked_in_a_formatted_line(message, expected):
    assert formatted(message) == expected


def test_a_key_inside_a_traceback_is_masked_too():
    line = formatted("call failed", exc=RuntimeError("Incorrect API key provided: sk-wrong."))
    assert "sk-wrong" not in line
    assert "sk-***" in line


def test_configure_logging_installs_the_masking_formatter(caplog):
    configure_logging("INFO")
    handlers = logging.getLogger().handlers
    assert handlers
    assert all(isinstance(h.formatter, RedactingFormatter) for h in handlers)


def contained(error: Exception) -> None:
    try:
        raise error  # noqa: TRY301 - the helper must run inside a handler
    except Exception:
        log_contained_failure(logging.getLogger("contained"), "read failed")


@pytest.mark.parametrize(
    "error",
    [
        KnowledgeBaseUnavailable("db down"),
        EmbeddingUnavailable("api down"),
        psycopg.OperationalError("connection refused"),
    ],
)
def test_an_expected_outage_is_one_warning_line_without_a_traceback(caplog, error):
    with caplog.at_level(logging.DEBUG, logger="contained"):
        contained(error)
    [record] = caplog.records
    assert record.levelno == logging.WARNING
    assert record.exc_info is None
    assert "read failed" in record.getMessage()
    assert str(error) in record.getMessage()


@pytest.mark.parametrize("error", [RuntimeError("bug"), ValueError("bad")])
def test_any_other_failure_keeps_its_traceback_at_error(caplog, error):
    with caplog.at_level(logging.DEBUG, logger="contained"):
        contained(error)
    [record] = caplog.records
    assert record.levelno == logging.ERROR
    assert record.exc_info is not None
    assert record.exc_info[1] is error


def json_line(
    message: str, *args: object, exc: Exception | None = None, **extra: object
) -> dict[str, Any]:
    record = logging.LogRecord(
        "rag_system.x",
        logging.WARNING,
        __file__,
        1,
        message,
        args,
        (type(exc), exc, None) if exc else None,
    )
    record.query_id = "q-1"
    for key, value in extra.items():
        setattr(record, key, value)
    line = JsonFormatter().format(record)
    assert "\n" not in line, "one record is one line"
    entry: dict[str, Any] = json.loads(line)
    return entry


def test_the_json_format_has_the_fields_a_log_platform_indexes():
    entry = json_line("answered %s", "q", status=200, duration_ms=12.5)
    assert entry["level"] == "WARNING"
    assert entry["logger"] == "rag_system.x"
    assert entry["query_id"] == "q-1"
    assert entry["message"] == "answered q"
    assert entry["time"].endswith("+00:00")
    assert (entry["status"], entry["duration_ms"]) == (200, 12.5)  # fields passed with extra=
    assert "args" not in entry  # the standard attributes of a record are not repeated
    assert "exception" not in entry


def test_the_json_format_masks_secrets_in_the_message_and_the_traceback():
    entry = json_line(
        "connect postgresql://rag:s3cret@db/rag", exc=RuntimeError("bad key sk-wrong")
    )
    assert entry["message"] == "connect postgresql://rag:***@db/rag"
    assert "sk-wrong" not in entry["exception"]
    assert "RuntimeError" in entry["exception"]


def test_configure_logging_installs_the_json_formatter_and_routes_uvicorn():
    uvicorn_error = logging.getLogger("uvicorn.error")
    uvicorn_error.addHandler(logging.NullHandler())
    uvicorn_error.propagate = False
    try:
        configure_logging("INFO", "json")
        assert all(isinstance(h.formatter, JsonFormatter) for h in logging.getLogger().handlers)
        assert uvicorn_error.handlers == []
        assert uvicorn_error.propagate
        assert logging.getLogger("uvicorn.access").level == logging.WARNING
    finally:
        configure_logging("INFO")
