"""Typed application settings, read from environment variables and ``.env``."""

from collections.abc import Generator
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import psycopg
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from rag_system.models import Domain, ModelRole, ReasoningEffort
from rag_system.pipeline import DEFAULT_PRESET, check_preset
from rag_system.utils import LogFormat, check_schema_name

# The ``.env`` next to ``pyproject.toml``, found from any working directory: the notebook
# kernel runs in ``notebooks/`` and scripts may be started from elsewhere.
PROJECT_ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


_MASK = "***"
_UNPARSEABLE_DSN = "<unparseable connection string hidden>"


def mask_dsn(dsn: str) -> str:
    """The connection string with its password hidden, whatever form it was written in.

    libpq accepts URLs (``postgresql://user:pw@host/db``, also ``?password=pw``) and
    ``key=value`` strings, so the DSN is parsed rather than pattern-matched and shown in the
    ``key=value`` form. A string that cannot be parsed is hidden completely.
    """
    try:
        params = conninfo_to_dict(dsn)
    except psycopg.ProgrammingError:
        return _UNPARSEABLE_DSN
    if "password" in params:
        params["password"] = _MASK
    return make_conninfo("", **params)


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
    # Reads an index variant built by ``scripts/build_index_variant.py`` instead of the real
    # knowledge base (which lives in the default schema); never ``public``.
    postgres_schema: str | None = None
    log_level: str = "INFO"
    log_format: LogFormat = "text"  # "json": one JSON object per line, for a log platform
    llm_classifier_model: str | None = None  # a smaller model for routing; default: primary
    llm_conflict_model: str | None = None  # model for conflict detection; default: primary
    llm_review_model: str | None = None  # model for the offline review; default: primary
    # How long reasoning models think before answering; None leaves the model's own default.
    # OpenAI models only; models that do not reason (gpt-4*, gpt-3.5*) never receive it.
    llm_reasoning_effort: ReasoningEffort | None = None  # primary model, every role
    # Per-role override of ``llm_reasoning_effort``. Environment form: ``grader=minimal,...``.
    llm_reasoning_effort_by_role: Annotated[dict[ModelRole, ReasoningEffort], NoDecode] = {}
    # The fallback model is often another model generation that accepts other values.
    llm_fallback_reasoning_effort: ReasoningEffort | None = None  # fallback model, every role
    # LangSmith tracing; copied into the environment by ``utils.configure_tracing``.
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str | None = None
    max_query_chars: int = Field(2000, gt=0)
    max_doc_bytes: int = Field(200_000, gt=0)  # largest document the knowledge base accepts
    # Key required in the X-Admin-Key header of the write endpoints; unset leaves them open.
    admin_api_key: SecretStr | None = None
    request_timeout_s: float = Field(60, gt=0)  # one whole request (504 when exceeded)
    vector_backend: Literal["pgvector"] = "pgvector"  # which VectorStoreManager strategy to use
    db_pool_max_size: int = Field(12, ge=1)  # pool connections; see the sizing rule above
    db_app_pool_size: int = Field(3, ge=1)  # pool for tickets and logs (separate from searches)
    db_pool_timeout_s: float = Field(10, gt=0)  # waiting for a free connection
    db_connect_timeout_s: int = Field(3, ge=1)  # one connection attempt (whole seconds)
    db_statement_timeout_ms: int = Field(5000, gt=0)  # one SQL statement
    store_retry_after_s: float = Field(5, ge=0)  # fail fast this long after a failed open
    agent_timeout_s: float = Field(30, gt=0)  # one domain agent; on expiry: status timeout
    # The RAG pipeline of a run that names no preset (see ``rag_system.pipeline.PRESETS``).
    pipeline_preset: str = DEFAULT_PRESET
    strategy_timeout_s: float = Field(15, gt=0)  # one optional step (rewrite, HyDE, rerank)
    # Domains that get an agent. A domain the classifier asks for that is not enabled is
    # reported as unavailable. Environment form: ``ENABLED_DOMAINS=technical,compliance``.
    enabled_domains: Annotated[list[Domain], NoDecode, Field(min_length=1)] = list(Domain)
    # Domains whose agent fails on purpose (to demonstrate partial answers); ignored in prod.
    fault_injection_domains: Annotated[list[Domain], NoDecode] = []
    app_env: Literal["dev", "test", "prod"] = "dev"
    demo_max_tokens: int = Field(400_000, gt=0)  # the notebook stops asking when it is used up
    # Confidence levels (score at or above ``conf_high`` is high, at or above ``conf_low``
    # medium) and the similarity range that maps to retrieval strength 0..1. Picked from a
    # calibration run (``uv run poe calibrate``). 0.85 is calibrated for the default models
    # (gpt-5-nano at minimal effort): their highest score for an unanswerable question is 0.84.
    # The stronger configuration in ``.env.example`` was calibrated on its own and uses 0.75.
    conf_high: float = Field(0.85, le=1)
    conf_low: float = Field(0.40, ge=0)
    conf_sim_low: float = 0.25
    conf_sim_high: float = 0.60
    conflict_timeout_s: float = Field(25, gt=0)  # the conflict detector; on expiry: skipped
    log_timeout_s: float = Field(2, gt=0)  # recording a query log entry; on expiry: skipped
    weights_cache_s: float = Field(10, ge=0)  # how long learned weights are reused
    # The routing guard (``rag_system.routing_guard``): after the classifier, a domain it did not
    # choose is added when its best chunk is at least this similar to the question (cosine,
    # measured by ``uv run poe calibrate-guard``), and an answer from an added ("secondary")
    # domain has its confidence and conflict score multiplied by the weight.
    routing_guard_similarity: float = Field(0.5, ge=0, le=1)
    routing_secondary_weight: float = Field(0.8, gt=0, le=1)
    # How the system learns from feedback (see ``rag_system.learning.LearningPolicy``): the rates
    # at which a weight follows an expert verdict or an incorrect source, and of one report of
    # the offline review; the range of a weight; where each verdict and an incorrect source pull
    # a weight (0 = unreliable, 1 = reliable); and how many independent reports the offline
    # review needs before it proposes a change.
    learning_rate_explicit: float = Field(0.2, gt=0, lt=1)
    learning_rate_overall: float = Field(0.1, gt=0, lt=1)
    learning_rate_review: float = Field(0.2, gt=0, lt=1)
    learning_weight_min: float = Field(0.2, ge=0, lt=1)
    learning_weight_max: float = Field(1.0, gt=0, le=1)
    learning_target_good: float = Field(1.0, ge=0, le=1)
    learning_target_wrong: float = Field(0.0, ge=0, le=1)
    learning_target_incomplete: float = Field(0.5, ge=0, le=1)
    learning_target_incorrect: float = Field(0.0, ge=0, le=1)
    learning_review_min_reports: int = Field(2, ge=1)
    review_timeout_s: float = Field(60, gt=0)  # one judgement of the offline review
    review_concurrency: int = Field(4, ge=1)  # judgements (model calls) in flight at once
    escalation_timeout_s: float = Field(3, gt=0)  # recording tickets; on expiry: no ticket id
    authority_weight_official: float = Field(1.0, ge=0)  # source authority in conflict scoring
    authority_weight_wiki: float = Field(0.5, ge=0)
    conflict_margin: float = Field(0.15, ge=0, lt=1)  # closer scores than this stay unresolved
    # Evaluation data (``scripts/eval_data.py``). No default model: the choice is the user's.
    eval_card_model: str | None = None  # writes the document cards
    eval_card_reasoning_effort: ReasoningEffort | None = None  # None: the model's own default
    eval_question_model: str | None = None  # writes the questions, from the cards only
    eval_question_reasoning_effort: ReasoningEffort | None = None
    eval_judge_model: str | None = None  # reads the documents and labels each question
    eval_judge_reasoning_effort: ReasoningEffort | None = None
    # Grades the system's answers against the key facts. Not the system's own models and not the
    # question writer (checked per profile), so it is not set per profile.
    eval_answer_judge_model: str = "gpt-5.4"
    eval_answer_judge_reasoning_effort: ReasoningEffort | None = "low"
    eval_concurrency: int = Field(4, ge=1)  # model calls in flight at once
    eval_card_max_chars: int = Field(24_000, ge=1000)  # longer documents are summarised in parts

    @field_validator("postgres_schema", mode="before")
    @classmethod
    def _valid_schema(cls, value: object) -> object:
        """Empty means the default schema; a name must be a safe, non-reserved one."""
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        return check_schema_name(str(value).strip())

    @field_validator("pipeline_preset")
    @classmethod
    def _known_preset(cls, value: str) -> str:
        """Fail at startup for a preset name that does not exist (the message lists them)."""
        return check_preset(value)

    @field_validator(
        "llm_reasoning_effort",
        "llm_fallback_reasoning_effort",
        "eval_card_reasoning_effort",
        "eval_question_reasoning_effort",
        "eval_judge_reasoning_effort",
        "eval_answer_judge_reasoning_effort",
        mode="before",
    )
    @classmethod
    def _empty_effort_is_the_default(cls, value: object) -> object:
        """Let an empty value (or ``default``) mean the model's own default."""
        if isinstance(value, str) and value.strip().lower() in ("", "default"):
            return None
        return value

    @field_validator("llm_reasoning_effort_by_role", mode="before")
    @classmethod
    def _split_role_pairs(cls, value: object) -> object:
        """Accept ``role=effort,role=effort`` (the natural environment variable form)."""
        if not isinstance(value, str):
            return value
        pairs: dict[str, str] = {}
        for part in (p.strip() for p in value.split(",")):
            if not part:
                continue
            role, sep, effort = (text.strip() for text in part.partition("="))
            if not (sep and role and effort):
                raise ValueError(f"expected role=effort, got {part!r}")
            if role in pairs:
                raise ValueError(f"role {role!r} is given twice")
            pairs[role] = effort
        return pairs

    @field_validator("enabled_domains", "fault_injection_domains", mode="before")
    @classmethod
    def _split_domain_list(cls, value: object) -> object:
        """Accept a comma-separated string (the natural environment variable form)."""
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        return value

    @model_validator(mode="after")
    def _confidence_bounds_are_ordered(self) -> Self:
        """Require ``0 <= low < high <= 1`` and ``sim_low < sim_high``."""
        if not 0 <= self.conf_low < self.conf_high <= 1:
            raise ValueError(
                f"CONF_LOW ({self.conf_low:g}) must be lower than CONF_HIGH ({self.conf_high:g})"
            )
        if not self.conf_sim_low < self.conf_sim_high:
            raise ValueError(
                f"CONF_SIM_LOW ({self.conf_sim_low:g}) must be lower than "
                f"CONF_SIM_HIGH ({self.conf_sim_high:g})"
            )
        return self

    @model_validator(mode="after")
    def _weight_range_is_ordered(self) -> Self:
        """Require ``learning_weight_min < learning_weight_max``."""
        if not self.learning_weight_min < self.learning_weight_max:
            raise ValueError(
                f"LEARNING_WEIGHT_MIN ({self.learning_weight_min:g}) must be lower than "
                f"LEARNING_WEIGHT_MAX ({self.learning_weight_max:g})"
            )
        return self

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

    def __repr_args__(self) -> Generator[tuple[str | None, Any], None, None]:
        """Show the settings without the database password (``print(settings)`` is safe)."""
        for name, value in super().__repr_args__():
            yield (name, mask_dsn(value) if name == "postgres_dsn" else value)

    def primary_model_for(self, role: ModelRole) -> str:
        """The primary model of ``role``: routing, conflicts and the review may use their own."""
        own = {
            ModelRole.CLASSIFIER: self.llm_classifier_model,
            ModelRole.CONFLICT: self.llm_conflict_model,
            ModelRole.REVIEW: self.llm_review_model,
        }
        return own.get(role) or self.llm_primary_model

    def reasoning_effort_for(self, role: ModelRole) -> ReasoningEffort | None:
        """The primary model's reasoning effort for ``role``; a per-role value wins."""
        return self.llm_reasoning_effort_by_role.get(role, self.llm_reasoning_effort)


@lru_cache
def get_settings() -> Settings:
    """Return the settings, read once per process."""
    return Settings()
