"""Question embeddings for the near-duplicate check, cached like the model answers."""

import math
from collections.abc import Sequence
from typing import Protocol

from langchain_core.embeddings import Embeddings

from rag_system.evaluation.cache import ResponseCache, cache_key
from rag_system.evaluation.llm_calls import CallStats


class Embedder(Protocol):
    """Turns texts into vectors."""

    stats: CallStats

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """One vector per text, in order."""
        ...


class CachedEmbedder:
    """The configured embedding model with a cache; only unseen texts reach the provider."""

    def __init__(
        self, embeddings: Embeddings, cache: ResponseCache, *, model: str, dimensions: int
    ) -> None:
        self._embeddings = embeddings
        self._cache = cache
        self._label = f"embedding:{model}"
        self._dimensions = str(dimensions)
        self.stats = CallStats()

    def _key(self, text: str) -> str:
        return cache_key(self._label, self._dimensions, text)

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Vectors for ``texts``; the missing ones come from one provider call."""
        vectors: dict[str, list[float]] = {}
        for text in dict.fromkeys(texts):
            stored = self._cache.get(self._key(text))
            if stored is not None and isinstance(stored.get("vector"), list):
                vectors[text] = stored["vector"]
                self.stats.cache_hits += 1
        missing = [t for t in dict.fromkeys(texts) if t not in vectors]
        if missing:
            fresh = await self._embeddings.aembed_documents(missing)
            self.stats.calls += 1
            for text, vector in zip(missing, fresh, strict=True):
                vectors[text] = vector
                self._cache.put(self._key(text), {"vector": vector})
        return [vectors[t] for t in texts]


def unit(vector: Sequence[float]) -> list[float]:
    """The vector scaled to length 1 (a zero vector stays zero)."""
    norm = math.sqrt(math.sumprod(vector, vector))
    return [x / norm for x in vector] if norm else list(vector)


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity of two vectors of the same length."""
    na, nb = math.sqrt(math.sumprod(a, a)), math.sqrt(math.sumprod(b, b))
    return math.sumprod(a, b) / (na * nb) if na and nb else 0.0
