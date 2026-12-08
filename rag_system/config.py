"""Typed application settings, read from environment variables and ``.env``."""

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from rag_system.models import Domain

# The ``.env`` next to ``pyproject.toml``, found from any working directory: the notebook
# kernel runs in ``notebooks/`` and scripts may be started from elsewhere.
PROJECT_ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


class Settings(BaseSettings):
    """All configuration in one validated object.

    Missing required values (such as the API key) fail at startup with a clear error.
    Sources, highest priority first: real environment variables, a ``.env`` in the working
    directory, the project's ``.env`` (``PROJECT_ENV_FILE``).

    **Sizing the connection pool.** One search holds up to 2 connections at once (the dense
    and the keyword leg) and then 1 more for the document details, so each running agent needs
    up to 2. Requests that wait for a connection give up after ``db_pool_timeout_s`` and that
    agent is reported as failed. For no waiting at all::

        db_pool_max_size >= 2 x agents per request x concurrent requests

    The default of 12 serves one request with three agents (6) plus headroom, and two such
    requests at the same time; more concurrent requests queue briefly in the pool. Keep the
    total below Postgres' ``max_connections`` across all application processes.
    """

    model_config = SettingsConfigDict(env_file=(PROJECT_ENV_FILE, ".env"), extra="ignore")

    openai_api_key: SecretStr
    llm_primary_model: str
    llm_fallback_model: str
    # Optional second-provider fallback slot; skipped unless fully configured.
    llm_secondary_provider: str | None = None
    llm_secondary_model: str | None = None
    llm_secondary_api_key: SecretStr | None = None
    embedding_model: str = "text-embedding-3-large"
    embedding_dimensions: int = Field(1536, gt=0)  # must match the model; the tables use it
    postgres_dsn: str = "postgresql://rag:rag@localhost:5433/rag"
    log_level: str = "INFO"
    llm_classifier_model: str | None = None  # a smaller model for routing; default: primary
    max_query_chars: int = Field(2000, gt=0)
    request_timeout_s: float = Field(60, gt=0)  # one whole request (504 when exceeded)
    vector_backend: Literal["pgvector"] = "pgvector"  # which VectorStoreManager strategy to use
    db_pool_max_size: int = Field(12, ge=1)  # pool connections; see the sizing rule above
    db_pool_timeout_s: float = Field(10, gt=0)  # waiting for a free connection
    db_connect_timeout_s: int = Field(3, ge=1)  # one connection attempt (whole seconds)
    db_statement_timeout_ms: int = Field(5000, gt=0)  # one SQL statement
    store_retry_after_s: float = Field(5, ge=0)  # fail fast this long after a failed open
    agent_timeout_s: float = Field(30, gt=0)  # one domain agent; on expiry: status timeout
    # Domains that get an agent. A domain the classifier asks for that is not enabled is
    # reported as unavailable. Environment form: ``ENABLED_DOMAINS=technical,compliance``.
    enabled_domains: Annotated[list[Domain], NoDecode, Field(min_length=1)] = list(Domain)
    # Domains whose agent fails on purpose (to demonstrate partial answers); ignored in prod.
    fault_injection_domains: Annotated[list[Domain], NoDecode] = []
    app_env: Literal["dev", "test", "prod"] = "dev"

    @field_validator("enabled_domains", "fault_injection_domains", mode="before")
    @classmethod
    def _split_domain_list(cls, value: object) -> object:
        """Accept a comma-separated string (the natural environment variable form)."""
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        return value

    @model_validator(mode="after")
    def _agent_timeout_fits_in_request(self) -> Self:
        """Require the agent limit to be below the request limit.

        Otherwise it could never fire: the request-level 504 would always cancel the run
        first, and the partial answer of the agents that did finish would be lost.
        """
        if self.agent_timeout_s >= self.request_timeout_s:
            raise ValueError(
                f"AGENT_TIMEOUT_S ({self.agent_timeout_s:g}) must be lower than "
                f"REQUEST_TIMEOUT_S ({self.request_timeout_s:g})"
            )
        return self


@lru_cache
def get_settings() -> Settings:
    """Return the settings, read once per process."""
    return Settings()
