"""Model access layer: the only place that creates chat models and embeddings.

Fallback chain: primary model (with built-in retries) -> same-provider fallback
model -> optional second-provider model. The composition root (``wiring``) calls
``get_chat_model``, ``get_structured_model`` and ``get_embeddings``; nothing else builds models.
"""

import importlib
import logging
from collections.abc import Sequence
from typing import Any

import openai
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import BaseModel

from rag_system.config import Settings

logger = logging.getLogger(__name__)

TIMEOUT_SECONDS = 60
MAX_RETRIES = 2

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

    Pure function (takes model objects), so tests can pass fakes.
    """
    return primary.with_fallbacks(fallbacks) if fallbacks else primary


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


def _openai_chat(settings: Settings, model: str) -> ChatOpenAI:
    return ChatOpenAI(
        model=model,
        api_key=settings.openai_api_key,
        timeout=TIMEOUT_SECONDS,
        max_retries=MAX_RETRIES,
    )


def _chat_models(settings: Settings, primary_model: str | None = None) -> list[BaseChatModel]:
    """Primary, same-provider fallback and (if configured) second-provider model, in order."""
    models: list[BaseChatModel] = [
        _openai_chat(settings, primary_model or settings.llm_primary_model),
        _openai_chat(settings, settings.llm_fallback_model),
    ]
    if (secondary := build_secondary(settings)) is not None:
        models.append(secondary)
    return models


def get_chat_model(settings: Settings) -> Runnable[Any, Any]:
    """Chat model with the full fallback chain."""
    primary, *fallbacks = _chat_models(settings)
    return build_chain(primary, fallbacks)


def get_structured_model(
    settings: Settings, schema: type[BaseModel], *, primary_model: str | None = None
) -> Runnable[Any, Any]:
    """Chat model that returns a validated ``schema`` object, with the full fallback chain.

    ``primary_model`` replaces the configured primary model (used to run a cheaper model for a
    small task such as routing); the fallbacks stay the same.

    ``with_structured_output`` is applied to **each** model *before* chaining the fallbacks:
    a fallback chain built first would hand the fallback models a plain-text request.
    """
    models = _chat_models(settings, primary_model)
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
