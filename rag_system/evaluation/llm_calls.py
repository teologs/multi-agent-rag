"""Structured model calls for evaluation data: cached, limited in number, and counted.

``Backend`` is the one seam to the provider; tests pass a fake, the real one wraps a LangChain
chat model. ``CachedLlm`` adds what every evaluation step needs on top: the response cache, a
cap on calls in flight and the call and token counts a run reports.
"""

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Protocol, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from pydantic import BaseModel, ValidationError

from rag_system.evaluation.cache import ResponseCache, cache_key
from rag_system.prompts import render_prompt

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Usage:
    """Tokens one call used."""

    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(frozen=True)
class BackendReply[T: BaseModel]:
    """A validated answer and what it cost."""

    value: T
    usage: Usage


class Backend(Protocol):
    """Asks a model for an object of ``schema``."""

    async def ask[T: BaseModel](
        self, messages: list[BaseMessage], schema: type[T]
    ) -> BackendReply[T]:
        """One call. Raises on a provider error or an answer that does not fit the schema."""
        ...


class ChatBackend:
    """The real backend: a chat model with structured output."""

    def __init__(self, chat: BaseChatModel) -> None:
        self._chat = chat

    async def ask[T: BaseModel](
        self, messages: list[BaseMessage], schema: type[T]
    ) -> BackendReply[T]:
        """Call the model; the reply is parsed into ``schema``."""
        runnable = self._chat.with_structured_output(schema, include_raw=True)
        result = cast("dict[str, Any]", await runnable.ainvoke(messages))
        parsed = result["parsed"]
        if not isinstance(parsed, schema):
            raise TypeError(
                f"the model's answer did not fit {schema.__name__}: {result['parsing_error']}"
            )
        raw = result["raw"]
        meta = raw.usage_metadata if isinstance(raw, AIMessage) else None
        usage = Usage(meta["input_tokens"], meta["output_tokens"]) if meta else Usage()
        return BackendReply(parsed, usage)


@dataclass
class CallStats:
    """What a run did: model calls made, answers read from the cache, tokens used."""

    calls: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class CachedLlm:
    """One model and reasoning effort, with a cache, a concurrency cap and counters."""

    def __init__(
        self,
        backend: Backend,
        cache: ResponseCache,
        *,
        model: str,
        effort: str | None,
        concurrency: int = 4,
    ) -> None:
        self.model = model
        self.effort = effort
        self.stats = CallStats()
        self._backend = backend
        self._cache = cache
        self._slots = asyncio.Semaphore(concurrency)

    async def ask[T: BaseModel](self, messages: list[BaseMessage], schema: type[T]) -> T:
        """The answer to ``messages`` as ``schema``: from the cache, or from one model call."""
        key = cache_key(self.model, self.effort, render_prompt(messages))
        if (stored := self._cache.get(key)) is not None:
            try:
                value = schema.model_validate(stored["response"])
            except (KeyError, ValidationError):
                logger.warning(
                    "Cache entry %s does not fit %s; recomputing", key[:12], schema.__name__
                )
                self._cache.discard(key)
            else:
                self.stats.cache_hits += 1
                return value
        async with self._slots:
            reply = await self._backend.ask(messages, schema)
        self.stats.calls += 1
        self.stats.input_tokens += reply.usage.input_tokens
        self.stats.output_tokens += reply.usage.output_tokens
        self._cache.put(
            key,
            {
                "model": self.model,
                "effort": self.effort,
                "schema": schema.__name__,
                "response": reply.value.model_dump(mode="json"),
            },
        )
        return reply.value
