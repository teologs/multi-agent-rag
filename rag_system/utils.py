"""Shared helpers: logging setup."""

import logging

_NOISY_LOGGERS = ("httpx", "httpx2", "httpcore", "openai", "urllib3")


def configure_logging(level: str = "INFO") -> None:
    """Configure the root logger once: ``time level logger message``.

    Third-party loggers that log every HTTP request are kept at WARNING.
    """
    logging.basicConfig(
        level=level.upper(),
        format="%(asctime)s %(levelname)-7s %(name)s %(message)s",
        force=True,
    )
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
