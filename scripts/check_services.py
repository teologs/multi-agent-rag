"""Smoke test of every service: settings, Postgres + pgvector, OpenAI chat and embeddings.

Run with ``uv run poe check``. Prints which OpenAI models your key can use, so you can
pick LLM_PRIMARY_MODEL / LLM_FALLBACK_MODEL for ``.env``.
"""

import asyncio
import re
import sys

from openai import AsyncOpenAI

from rag_system.config import get_settings
from rag_system.health import check_database
from rag_system.llm import get_chat_model, get_embeddings
from rag_system.utils import configure_logging

CHAT_OR_EMBEDDING = re.compile(r"^(gpt-|chatgpt-|o\d|text-embedding-)")


def section(title: str) -> None:
    """Print a section heading."""
    print(f"\n== {title}")


async def main() -> int:
    """Check every service and return the process exit code."""
    try:
        settings = get_settings()
    except Exception as exc:  # pydantic ValidationError: print it readably
        print(f"Settings error (is .env filled in?):\n{exc}")
        return 1
    configure_logging(settings.log_level)
    failures = 0

    section("Settings (secrets masked)")
    print(settings)

    section("Postgres")
    result = await check_database(settings.postgres_dsn)
    print(result)
    if any(v != "ok" for v in result.values()):
        failures += 1
        print("FAILED (is the database up? try `uv run poe up`)")

    section("OpenAI models your key can use (chat + embedding)")
    try:
        async with AsyncOpenAI(api_key=settings.openai_api_key.get_secret_value()) as client:
            ids = sorted(
                [m.id async for m in client.models.list() if CHAT_OR_EMBEDDING.match(m.id)]
            )
        print("\n".join(ids))
    except Exception as exc:
        failures += 1
        print(f"FAILED: {type(exc).__name__}: {exc}")

    section("Chat call (through the fallback chain)")
    try:
        reply = await get_chat_model(settings).ainvoke("Reply with the single word: pong")
        print("reply:", reply.content)
        print("answered by:", reply.response_metadata.get("model_name"))
        print(f"(primary={settings.llm_primary_model}, fallback={settings.llm_fallback_model})")
    except Exception as exc:
        failures += 1
        print(f"FAILED: {type(exc).__name__}: {exc}")

    section("Embedding call")
    try:
        vector = await get_embeddings(settings).aembed_query("hello")
        print(f"model={settings.embedding_model} vector length={len(vector)}")
    except Exception as exc:
        failures += 1
        print(f"FAILED: {type(exc).__name__}: {exc}")

    print(f"\n{'All checks passed' if not failures else f'{failures} check(s) failed'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
