"""Shared helpers: logging setup, per-request ids in log lines and tracing configuration."""

import json
import logging
import os
import re
import sys
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Literal, Protocol

import psycopg
from pydantic import SecretStr

from rag_system.errors import RagError

logger = logging.getLogger(__name__)

HTTP_UNAVAILABLE = 503

_SCHEMA_NAME = re.compile(r"[a-z][a-z0-9_]{0,40}")
_RESERVED_SCHEMAS = frozenset({"public", "information_schema"})


def check_schema_name(name: str) -> str:
    """``name`` if it is a safe name for an index variant's schema, else ``ValueError``.

    Lower-case letters, digits and underscores only (the name is used in SQL and in the
    connection's ``search_path``), and never ``public``, where the real knowledge base lives.
    """
    if name in _RESERVED_SCHEMAS or name.startswith("pg_"):
        raise ValueError(f"the schema {name!r} is reserved; choose another name")
    if not _SCHEMA_NAME.fullmatch(name):
        raise ValueError(
            f"invalid schema name {name!r}: use lower-case letters, digits and underscores, "
            "starting with a letter (at most 41 characters)"
        )
    return name


_NOISY_LOGGERS = ("httpx", "httpx2", "httpcore", "openai", "urllib3")
# Uvicorn's own loggers bring their own handlers and format; they are routed to ours instead, so
# every line has one format. Its access log is replaced by the API's own line per request.
_UVICORN_LOGGERS = ("uvicorn", "uvicorn.error")
_UVICORN_ACCESS = "uvicorn.access"

LogFormat = Literal["text", "json"]
TEXT_FORMAT = "%(asctime)s %(levelname)-7s [%(query_id)s] %(name)s %(message)s"

# The id of the request being handled. A ContextVar follows the flow of ``await`` calls (and
# the tasks LangGraph spawns), so every log line of one request can carry the same id.
query_id_var: ContextVar[str] = ContextVar("query_id", default="-")


class QueryIdFilter(logging.Filter):
    """Adds ``record.query_id`` so the log format can print it."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Attach the current query id to the record; never drops a record."""
        record.query_id = query_id_var.get()
        return True


# What a log line must never carry. A provider that rejects a key quotes it back in the error
# text ("Incorrect API key provided: sk-..."), and a connection error can quote a DSN, so both
# are masked in every formatted line, including tracebacks. ``sk-`` inside a word ("risk-based")
# is left alone.
_SECRET_PATTERNS = (
    (re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_*-]+(?:\.+[A-Za-z0-9_*-]+)*"), "sk-***"),
    (re.compile(r"(://[^:/@\s]+:)[^@\s]+@"), r"\1***@"),
)


def redact(line: str) -> str:
    """``line`` with every secret-looking value (API key, DSN password) masked."""
    for pattern, replacement in _SECRET_PATTERNS:
        line = pattern.sub(replacement, line)
    return line


class RedactingFormatter(logging.Formatter):
    """The log formatter that masks API keys and DSN passwords in the finished line."""

    def format(self, record: logging.LogRecord) -> str:
        """The formatted record with every secret-looking value masked."""
        return redact(super().format(record))


# The attributes every LogRecord has; anything else on a record came in through ``extra=``.
_STANDARD_ATTRIBUTES = frozenset(
    vars(logging.LogRecord("", logging.INFO, "", 0, "", None, None))
) | {"message", "asctime", "query_id", "taskName"}


class JsonFormatter(RedactingFormatter):
    """One JSON object per line, for a log platform that indexes fields (Loki, Datadog, ...).

    Fields: ``time`` (UTC, ISO 8601), ``level``, ``logger``, ``query_id``, ``message``, an
    ``exception`` with the traceback when there is one, and every field passed with ``extra=``
    (for example the access log's ``method``, ``path``, ``status`` and ``duration_ms``). The
    finished line is masked like the text format, so a key in a message or a traceback never
    reaches the output.
    """

    def format(self, record: logging.LogRecord) -> str:
        """The record as one line of JSON, secrets masked."""
        entry: dict[str, object] = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "query_id": getattr(record, "query_id", "-"),
            "message": record.getMessage(),
        }
        entry |= {k: v for k, v in vars(record).items() if k not in _STANDARD_ATTRIBUTES}
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return redact(json.dumps(entry, default=str, ensure_ascii=False))


def configure_logging(level: str = "INFO", fmt: LogFormat = "text") -> None:
    """Configure the root logger once, as text or as one JSON object per line.

    Text: ``time level [query id] logger message``, for a terminal. JSON (``LOG_FORMAT=json``):
    for a log platform, which can then search every line of one request by ``query_id``.
    Uvicorn's loggers are routed through the same handler, and its access log is replaced by
    the API's own line per request. Third-party loggers that log every HTTP request are kept at
    WARNING. Keys and DSN passwords never reach the output in either format.
    """
    logging.basicConfig(level=level.upper(), force=True)
    formatter = JsonFormatter() if fmt == "json" else RedactingFormatter(TEXT_FORMAT)
    for handler in logging.getLogger().handlers:
        handler.setFormatter(formatter)
        handler.addFilter(QueryIdFilter())
    for name in _UVICORN_LOGGERS:
        uvicorn_logger = logging.getLogger(name)
        uvicorn_logger.handlers.clear()
        uvicorn_logger.propagate = True
    for name in (*_NOISY_LOGGERS, _UVICORN_ACCESS):
        logging.getLogger(name).setLevel(logging.WARNING)
    # While the database is down the pool retries in the background and warns on every try,
    # without a request to attach the warning to; each request already reports the outage once.
    logging.getLogger("psycopg.pool").setLevel(logging.ERROR)


def log_contained_failure(log: logging.Logger, message: str) -> None:
    """Log the exception being handled by a best-effort path, exactly once.

    An expected outage (a ``RagError`` that maps to 503, or a database error such as an
    unreachable server or a pool timeout) is one WARNING line, because a traceback adds nothing
    and every request would repeat it.
    Anything else is a bug or an unknown failure and keeps its traceback at ERROR. Call it only
    inside an ``except`` block.
    """
    exc = sys.exc_info()[1]
    outage = isinstance(exc, RagError) and exc.http_status == HTTP_UNAVAILABLE
    if outage or isinstance(exc, psycopg.OperationalError):
        log.warning("%s: %s", message, exc)
    else:
        log.error(message, exc_info=exc)


class TracingSettings(Protocol):
    """The settings ``configure_tracing`` reads (``Settings`` has them)."""

    langsmith_tracing: bool
    langsmith_api_key: SecretStr | None
    langsmith_project: str | None


def configure_tracing(settings: TracingSettings) -> bool:
    """Hand the LangSmith settings to the tracing library; return whether tracing is on.

    The library reads ``LANGSMITH_*`` from the process environment, not from our ``.env``
    reader, so the values are copied there. Nothing is set unless tracing is switched on and
    a key exists, a variable that is already set is never overwritten (the shell wins over
    ``.env``), and the key is never logged. Call it once at startup, before the first run:
    the library caches what it reads.
    """
    key = settings.langsmith_api_key
    if not settings.langsmith_tracing or key is None:
        return False
    wanted = {
        "LANGSMITH_TRACING": "true",
        "LANGSMITH_API_KEY": key.get_secret_value(),
        "LANGSMITH_PROJECT": settings.langsmith_project,
    }
    for name, value in wanted.items():
        if value:
            os.environ.setdefault(name, value)
    logger.info("LangSmith tracing is on (project %s)", os.environ.get("LANGSMITH_PROJECT", "-"))
    return True
