"""Smoke test of every service: settings, Postgres + pgvector, OpenAI chat and embeddings.

Run with ``uv run poe check``. Prints which OpenAI models your key can use, so you can
pick LLM_PRIMARY_MODEL / LLM_FALLBACK_MODEL for ``.env``, then the model and reasoning effort
of every role, and makes one tiny call per distinct model and effort: a value a model does not
accept fails here, with the API's list of the values it does accept.
"""

import asyncio
import re
import sys

from openai import AsyncOpenAI

from rag_system.config import get_settings
from rag_system.health import check_database
from rag_system.llm import ChatModelSpec, build_openai_chat, chat_model_specs, get_embeddings
from rag_system.models import ModelRole
from rag_system.utils import configure_logging, configure_tracing

CHAT_OR_EMBEDDING = re.compile(r"^(gpt-|chatgpt-|o\d|text-embedding-)")


def describe(spec: ChatModelSpec) -> str:
    """``model (effort)`` for one configured chat model."""
    return f"{spec.model} ({spec.reasoning_effort or 'default effort'})"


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
    configure_tracing(settings)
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

    section("Chat models per role: primary, then fallback (reasoning effort)")
    specs = {role: chat_model_specs(settings, role) for role in ModelRole}
    for role, chain in specs.items():
        print(f"{role:<11} " + "  ->  ".join(describe(spec) for spec in chain))

    section("Chat call per distinct model and reasoning effort")
    for spec in dict.fromkeys(spec for chain in specs.values() for spec in chain):
        try:
            reply = await build_openai_chat(settings, spec).ainvoke(
                "Reply with the single word: pong"
            )
            answered_by = reply.response_metadata.get("model_name")
            print(f"ok      {describe(spec)}: {reply.content!r} (answered by {answered_by})")
        except Exception as exc:
            failures += 1
            print(f"FAILED  {describe(spec)}: {type(exc).__name__}: {exc}")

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
