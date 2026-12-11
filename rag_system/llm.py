"""Model access layer: the only place that creates chat models and embeddings.

Fallback chain: primary model (with built-in retries) -> same-provider fallback
model -> optional second-provider model. The composition root (``wiring``) calls
``get_chat_model``, ``get_structured_model`` and ``get_embeddings``; nothing else builds models.
"""

import importlib
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any

import openai
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import BaseModel

from rag_system.config import Settings
from rag_system.models import ModelRole, ReasoningEffort
from rag_system.usage import FALLBACK_TAG

logger = logging.getLogger(__name__)

TIMEOUT_SECONDS = 60
MAX_RETRIES = 2

# OpenAI model families that answer without reasoning; the API rejects ``reasoning_effort``
# for them. Every newer family reasons, so a deny-list keeps new model names working.
_NON_REASONING_PREFIXES = ("gpt-4", "gpt-3.5", "chatgpt-")

# Errors that mean "the provider cannot serve us right now" (network, timeout, rate limit,
# server error, rejected credentials), as opposed to a bug in our call. Only these may be
# reported to clients as a temporary outage; anything else must surface as an internal error.
PROVIDER_OUTAGE_ERRORS: tuple[type[Exception], ...] = (
    openai.APIConnectionError,  # includes APITimeoutError
    openai.RateLimitError,
    openai.InternalServerError,
    openai.AuthenticationError,
    openai.PermissionDeniedError,
    TimeoutError,
    OSError,
)

# provider name -> (module, class) of its LangChain chat model; packages are optional.
_SECONDARY_PROVIDERS = {
    "anthropic": ("langchain_anthropic", "ChatAnthropic"),
    "google": ("langchain_google_genai", "ChatGoogleGenerativeAI"),
}


def build_chain(
    primary: Runnable[Any, Any], fallbacks: Sequence[Runnable[Any, Any]]
) -> Runnable[Any, Any]:
    """Wrap ``primary`` so each model in ``fallbacks`` is tried in order if it fails.

    Each fallback carries ``FALLBACK_TAG``, so a recorder can see which model answered. Pure
    function (takes model objects), so tests can pass fakes.
    """
    if not fallbacks:
        return primary
    return primary.with_fallbacks([m.with_config(tags=[FALLBACK_TAG]) for m in fallbacks])


def build_secondary(settings: Settings) -> BaseChatModel | None:
    """Create the optional second-provider model, or return None (with one log line)."""
    provider = settings.llm_secondary_provider
    if not (provider and settings.llm_secondary_model and settings.llm_secondary_api_key):
        logger.info("Secondary LLM provider not configured; skipping")
        return None
    target = _SECONDARY_PROVIDERS.get(provider.lower())
    if target is None:
        logger.warning("Unsupported secondary provider %r; skipping", provider)
        return None
    try:
        cls: type[BaseChatModel] = getattr(importlib.import_module(target[0]), target[1])
    except ImportError:
        logger.warning("Package %s is not installed; skipping secondary provider", target[0])
        return None
    return cls(
        model=settings.llm_secondary_model,
        api_key=settings.llm_secondary_api_key.get_secret_value(),
        timeout=TIMEOUT_SECONDS,
    )


def accepts_reasoning_effort(model: str) -> bool:
    """False for the model families that do not reason and reject ``reasoning_effort``."""
    return not model.lower().startswith(_NON_REASONING_PREFIXES)


@dataclass(frozen=True)
class ChatModelSpec:
    """One OpenAI chat model as the configuration builds it."""

    model: str
    reasoning_effort: ReasoningEffort | None  # the value sent; None: the model's own default


@cache
def _log_effort_not_sent(model: str, effort: str) -> None:
    logger.warning("%s does not reason; reasoning effort %r is not sent to it", model, effort)


def _spec(model: str, effort: ReasoningEffort | None) -> ChatModelSpec:
    if effort is not None and not accepts_reasoning_effort(model):
        _log_effort_not_sent(model, effort)
        effort = None
    return ChatModelSpec(model, effort)


def chat_model_specs(settings: Settings, role: ModelRole) -> list[ChatModelSpec]:
    """The OpenAI models of ``role``'s fallback chain, in order: primary, then fallback.

    The primary model and its effort depend on the role; the fallback model is shared by every
    role and has its own effort, because another model generation accepts other values.
    """
    return [
        _spec(settings.primary_model_for(role), settings.reasoning_effort_for(role)),
        _spec(settings.llm_fallback_model, settings.llm_fallback_reasoning_effort),
    ]


def build_openai_chat(settings: Settings, spec: ChatModelSpec) -> ChatOpenAI:
    """One OpenAI chat model without fallbacks (``poe check`` tries each one on its own)."""
    effort = {"reasoning_effort": spec.reasoning_effort} if spec.reasoning_effort else {}
    return ChatOpenAI(
        model=spec.model,
        api_key=settings.openai_api_key,
        timeout=TIMEOUT_SECONDS,
        max_retries=MAX_RETRIES,
        **effort,
    )


def _chat_models(settings: Settings, role: ModelRole) -> list[BaseChatModel]:
    """Primary, same-provider fallback and (if configured) second-provider model, in order."""
    models: list[BaseChatModel] = [
        build_openai_chat(settings, spec) for spec in chat_model_specs(settings, role)
    ]
    if (secondary := build_secondary(settings)) is not None:
        models.append(secondary)
    return models


def get_chat_model(settings: Settings, *, role: ModelRole) -> Runnable[Any, Any]:
    """Chat model for ``role`` with the full fallback chain."""
    primary, *fallbacks = _chat_models(settings, role)
    return build_chain(primary, fallbacks)


def get_structured_model(
    settings: Settings, schema: type[BaseModel], *, role: ModelRole
) -> Runnable[Any, Any]:
    """Chat model for ``role`` that returns a validated ``schema`` object, with fallbacks.

    The role picks the primary model (routing, conflict detection and the review may use their
    own) and the reasoning effort; the fallbacks are the same for every role.

    ``with_structured_output`` is applied to **each** model *before* chaining the fallbacks:
    a fallback chain built first would hand the fallback models a plain-text request.
    """
    models = _chat_models(settings, role)
    primary, *fallbacks = (m.with_structured_output(schema) for m in models)
    return build_chain(primary, fallbacks)


def get_embeddings(settings: Settings) -> Embeddings:
    """Embedding model (changing it means re-embedding every chunk)."""
    # `dimensions` shortens text-embedding-3-* vectors to the size our tables use (1536),
    # so the large model fits the same schema and stays indexable by HNSW (limit 2000).
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        openai_api_key=settings.openai_api_key,  # the field name; "api_key" is only its alias
        dimensions=settings.embedding_dimensions,
    )
