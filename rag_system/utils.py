"""Shared helpers: logging setup and per-request ids in log lines."""

import logging
from contextvars import ContextVar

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
