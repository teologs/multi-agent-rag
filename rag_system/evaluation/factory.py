"""Builds the real model callers from the settings (the tests build theirs from fakes)."""

from rag_system.config import Settings
from rag_system.errors import ConfigurationError
from rag_system.evaluation.cache import ResponseCache
from rag_system.evaluation.cards import CardWriter
from rag_system.evaluation.embeddings import CachedEmbedder
from rag_system.evaluation.llm_calls import CachedLlm, ChatBackend
from rag_system.llm import (
    ChatModelSpec,
    accepts_reasoning_effort,
    build_openai_chat,
    get_embeddings,
)
from rag_system.models import ReasoningEffort


def effective_effort(model: str, effort: ReasoningEffort | None) -> ReasoningEffort | None:
    """The reasoning effort that is really sent: none for a model family that does not take one."""
    return effort if effort is not None and accepts_reasoning_effort(model) else None


def _cached_llm(
    settings: Settings, cache: ResponseCache, model: str, effort: ReasoningEffort | None
) -> CachedLlm:
    effort = effective_effort(model, effort)
    chat = build_openai_chat(settings, ChatModelSpec(model, effort))
    return CachedLlm(
        ChatBackend(chat), cache, model=model, effort=effort, concurrency=settings.eval_concurrency
    )


def create_card_writer(settings: Settings, cache: ResponseCache) -> CardWriter:
    """The card writer for ``EVAL_CARD_MODEL``; raises ``ConfigurationError`` when it is unset.

    A reasoning effort the model family does not take is dropped (as at runtime), so the cache
    key and the card record what was really sent.
    """
    model = settings.eval_card_model
    if not model:
        raise ConfigurationError("EVAL_CARD_MODEL is not set; there is no default card model")
    llm = _cached_llm(settings, cache, model, settings.eval_card_reasoning_effort)
    return CardWriter(llm, max_chars=settings.eval_card_max_chars)


def create_question_llm(settings: Settings, cache: ResponseCache) -> CachedLlm:
    """The question model (``EVAL_QUESTION_MODEL``) with its cache and call cap."""
    if not settings.eval_question_model:
        raise ConfigurationError("EVAL_QUESTION_MODEL is not set; there is no default")
    return _cached_llm(
        settings, cache, settings.eval_question_model, settings.eval_question_reasoning_effort
    )


def create_judge_llm(settings: Settings, cache: ResponseCache) -> CachedLlm:
    """The judge model (``EVAL_JUDGE_MODEL``) with its cache and call cap."""
    if not settings.eval_judge_model:
        raise ConfigurationError("EVAL_JUDGE_MODEL is not set; there is no default")
    return _cached_llm(
        settings, cache, settings.eval_judge_model, settings.eval_judge_reasoning_effort
    )


def create_answer_judge_llm(settings: Settings, cache: ResponseCache) -> CachedLlm:
    """The model that grades the system's answers (``EVAL_ANSWER_JUDGE_MODEL``), cached."""
    return _cached_llm(
        settings,
        cache,
        settings.eval_answer_judge_model,
        settings.eval_answer_judge_reasoning_effort,
    )


def create_embedder(settings: Settings, cache: ResponseCache) -> CachedEmbedder:
    """The embedding model of the knowledge base, cached (the near-duplicate check)."""
    return CachedEmbedder(
        get_embeddings(settings),
        cache,
        model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
    )
