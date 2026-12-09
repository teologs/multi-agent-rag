"""An on-disk cache of model responses, so a repeated run costs nothing.

The key is a hash of everything that decides the answer: the model, its reasoning effort and the
full prompt text. A response is stored as one JSON file per key; writes go through a temporary
file and a rename, so a crash or two writers of the same key never leave a half-written file.
"""

import hashlib
import json
import logging
import os
import uuid
from pathlib import Path
from typing import Any

from rag_system.evaluation.dataset import EVAL_DIR

logger = logging.getLogger(__name__)

CACHE_DIR = EVAL_DIR / "cache"


def cache_key(model: str, effort: str | None, prompt: str) -> str:
    """SHA-256 over model, reasoning effort and prompt (the fields cannot run into each other)."""
    payload = json.dumps([model, effort, prompt], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ResponseCache:
    """Get and put JSON responses by key. ``read=False`` skips reads but still writes."""

    def __init__(self, directory: Path = CACHE_DIR, *, read: bool = True) -> None:
        self._directory = directory
        self._read = read

    def _path(self, key: str) -> Path:
        return self._directory / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        """The stored response, or None on a miss.

        A file that cannot be read back as a JSON object is deleted with one warning, so the
        caller recomputes it and the next write replaces it.
        """
        if not self._read:
            return None
        path = self._path(key)
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        try:
            value = json.loads(text)
        except ValueError:
            value = None
        if not isinstance(value, dict):
            logger.warning("Cache file %s is corrupt; deleting it and recomputing", path.name)
            self.discard(key)
            return None
        return value

    def discard(self, key: str) -> None:
        """Remove one entry (no error when it is already gone)."""
        self._path(key).unlink(missing_ok=True)

    def put(self, key: str, value: dict[str, Any]) -> None:
        """Store ``value`` atomically; two writers of the same key leave one valid file."""
        self._directory.mkdir(parents=True, exist_ok=True)
        path = self._path(key)
        temporary = path.with_name(f".{key}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
        try:
            temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
