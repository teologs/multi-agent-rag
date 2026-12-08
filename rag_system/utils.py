"""Shared helpers: logging setup, per-request ids in log lines and tracing configuration."""

import logging
import os
from contextvars import ContextVar
from typing import Protocol

from pydantic import SecretStr

logger = logging.getLogger(__name__)

_NOISY_LOGGERS = ("httpx", "httpx2", "httpcore", "openai", "urllib3")

# The id of the request being handled. A ContextVar follows the flow of ``await`` calls (and
# the tasks LangGraph spawns), so every log line of one request can carry the same id.
query_id_var: ContextVar[str] = ContextVar("query_id", default="-")


class QueryIdFilter(logging.Filter):
    """Adds ``record.query_id`` so the log format can print it."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Attach the current query id to the record; never drops a record."""
        record.query_id = query_id_var.get()
        return True


def configure_logging(level: str = "INFO") -> None:
    """Configure the root logger once: ``time level [query id] logger message``.

    Third-party loggers that log every HTTP request are kept at WARNING.
    """
    logging.basicConfig(
        level=level.upper(),
        format="%(asctime)s %(levelname)-7s [%(query_id)s] %(name)s %(message)s",
        force=True,
    )
    for handler in logging.getLogger().handlers:
        handler.addFilter(QueryIdFilter())
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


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
