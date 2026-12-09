"""An optional step must never fail a request: it falls back and says so."""

import asyncio
import logging
from collections.abc import Awaitable, Callable

logger = logging.getLogger(__name__)


async def run_optional[T](
    name: str,
    step: Callable[[], Awaitable[T]],
    fallback: T,
    degraded: list[str],
    *,
    timeout_s: float,
) -> T:
    """Run ``step``; on any failure or after ``timeout_s`` return ``fallback`` instead.

    The step's name is appended to ``degraded`` (once) so the trace and the query log show that
    the run used the no-op twin. Cancellation is never contained.
    """
    try:
        async with asyncio.timeout(timeout_s):
            return await step()
    except Exception as exc:  # containment boundary: an optimisation must not fail a request
        logger.warning("%s failed (%s); using its no-op instead", name, type(exc).__name__)
        if name not in degraded:
            degraded.append(name)
        return fallback
