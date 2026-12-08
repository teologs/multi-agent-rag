"""Typed application settings, read from environment variables and ``.env``."""

from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All configuration in one validated object.

    Missing required values (such as the API key) fail at startup with a clear error.
    Real environment variables override values in ``.env``.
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
    db_pool_timeout_s: float = 10  # waiting for a free connection
    db_connect_timeout_s: int = 3  # one connection attempt
    db_statement_timeout_ms: int = 5000  # one SQL statement
    store_retry_after_s: float = 5  # after the store failed to open, fail fast for this long


@lru_cache
def get_settings() -> Settings:
    """Return the settings, read once per process."""
    return Settings()
