"""Typed application settings, read from environment variables and ``.env``."""

from functools import lru_cache
from typing import Annotated, Literal

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from rag_system.models import Domain


class Settings(BaseSettings):
    """All configuration in one validated object.

    Missing required values (such as the API key) fail at startup with a clear error.
    Real environment variables override values in ``.env``.

    **Sizing the connection pool.** One search holds up to 2 connections at once (the dense
    and the keyword leg) and then 1 more for the document details, so each running agent needs
    up to 2. Requests that wait for a connection give up after ``db_pool_timeout_s`` and that
    agent is reported as failed. For no waiting at all::

        db_pool_max_size >= 2 x agents per request x concurrent requests

    The default of 12 serves one request with three agents (6) plus headroom, and two such
    requests at the same time; more concurrent requests queue briefly in the pool. Keep the
    total below Postgres' ``max_connections`` across all application processes.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: SecretStr
    llm_primary_model: str
    llm_fallback_model: str
    # Optional second-provider fallback slot; skipped unless fully configured.
    llm_secondary_provider: str | None = None
    llm_secondary_model: str | None = None
    llm_secondary_api_key: SecretStr | None = None
    embedding_model: str = "text-embedding-3-large"
    embedding_dimensions: int = 1536  # must match the model; the vector tables use it
    postgres_dsn: str = "postgresql://rag:rag@localhost:5433/rag"
    log_level: str = "INFO"
    llm_classifier_model: str | None = None  # a smaller model for routing; default: primary
    max_query_chars: int = 2000
    request_timeout_s: float = 60
    vector_backend: Literal["pgvector"] = "pgvector"  # which VectorStoreManager strategy to use
    db_pool_max_size: int = 12  # connections in the pool; see the sizing rule in the docstring
    db_pool_timeout_s: float = 10  # waiting for a free connection
    db_connect_timeout_s: int = 3  # one connection attempt
    db_statement_timeout_ms: int = 5000  # one SQL statement
    store_retry_after_s: float = 5  # after the store failed to open, fail fast for this long
    agent_timeout_s: float = 30  # one domain agent; on expiry the domain is reported as timeout
    # Domains that get an agent. A domain the classifier asks for that is not enabled is
    # reported as unavailable. Environment form: ``ENABLED_DOMAINS=technical,compliance``.
    enabled_domains: Annotated[list[Domain], NoDecode] = list(Domain)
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


@lru_cache
def get_settings() -> Settings:
    """Return the settings, read once per process."""
    return Settings()
