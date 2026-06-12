"""Shared LangGraph node helpers: timing, structured logging, retry/backoff.

This module is the cross-agent plumbing every node wraps itself in (Section 4.0,
§11 folder map). It is deliberately **provider-agnostic** (it imports the
provider *error taxonomy* only, never a concrete provider or the OpenAI SDK) and
**pure/unit-testable** (no DB, no network, no LangGraph imports), so the retry
dispatch can be exercised with a plain fake node function.

What it provides
----------------
- :func:`retry_with_backoff` — await an async callable, retrying **only**
  :class:`~app.llm.provider.LLMRetryableError` with exponential backoff + jitter
  (Section 4.0 "Shared retry policy": ``max_attempts=3``, ``initial_interval=1.0``,
  ``backoff_factor=2.0``, ``jitter=True``). :class:`~app.llm.provider.LLMTerminalError`
  and :class:`~app.llm.provider.StructuredOutputError` are **not** retried — they
  fail fast (Section 3.7 error contract). Any other exception propagates unchanged.
- :func:`node_handler` — a decorator wrapping a node coroutine so it: binds an
  agent/node structlog logger, times the body with ``perf_counter``, logs a
  ``node.start`` / ``node.end`` (or ``node.error``) line, and runs the body under
  :func:`retry_with_backoff`. It records **no** ``llm_calls`` row — that is the
  provider's recorder (P2.4); graph_utils only times the node and threads the
  :class:`~app.llm.provider.LLMCallContext` the node hands to the provider.

Langfuse span emission (§12) is wired here: each node emits one ``<agent>.<node>``
span via :func:`app.core.tracing.get_tracer`, grouped under the run's ``trace_id``
when the node's state carries one. Tracing is a no-op unless the ``LANGFUSE_*``
keys are set, so this module stays pure/offline by default.
"""

from __future__ import annotations

import asyncio
import functools
import random
from collections.abc import Awaitable, Callable
from time import perf_counter
from typing import Any

from app.core.logging import bind_node_logger
from app.core.tracing import get_tracer
from app.llm.provider import LLMRetryableError

# Section 4.0 "Shared retry policy" defaults (RetryPolicy max_attempts=3,
# initial_interval=1.0, backoff_factor=2.0, jitter=True). Centralised here so the
# graph and the unit test agree on one source of truth.
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_INITIAL_INTERVAL = 1.0
DEFAULT_BACKOFF_FACTOR = 2.0
DEFAULT_JITTER = True


def _backoff_delay(
    attempt: int,
    *,
    initial_interval: float,
    backoff_factor: float,
    jitter: bool,
) -> float:
    """Compute the pre-retry sleep for a 1-based ``attempt`` (exponential).

    ``attempt`` is the number of the attempt that just failed (1 == the first
    try). Delay before attempt N+1 is ``initial_interval * backoff_factor**(N-1)``,
    optionally multiplied by a uniform jitter in ``[0.5, 1.0]`` to decorrelate
    concurrent retries (full-jitter-style, but bounded so the floor never drops
    to ~0). Never negative.
    """
    base = initial_interval * (backoff_factor ** (attempt - 1))
    if jitter:
        base *= random.uniform(0.5, 1.0)  # noqa: S311 — jitter, not crypto
    return max(0.0, base)


async def retry_with_backoff[T](
    func: Callable[[], Awaitable[T]],
    *,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    initial_interval: float = DEFAULT_INITIAL_INTERVAL,
    backoff_factor: float = DEFAULT_BACKOFF_FACTOR,
    jitter: bool = DEFAULT_JITTER,
    on_retry: Callable[[int, LLMRetryableError, float], None] | None = None,
) -> T:
    """Await ``func`` with retry-with-backoff on transient provider errors only.

    Retries **only** :class:`~app.llm.provider.LLMRetryableError` (HTTP 429/5xx,
    timeouts, connection resets translated by the provider) up to ``max_attempts``
    total tries; sleeps ``_backoff_delay`` between tries. The last
    :class:`LLMRetryableError` is re-raised once attempts are exhausted.

    :class:`~app.llm.provider.LLMTerminalError`,
    :class:`~app.llm.provider.StructuredOutputError`, and every non-provider
    exception **propagate immediately without a retry** (Section 3.7: a bare retry
    would not help). ``func`` is a zero-arg coroutine factory so it can be re-invoked
    cleanly each attempt; ``on_retry(attempt, error, delay)`` is an optional hook
    called just before each backoff sleep (used by :func:`node_handler` to log).
    """
    last_error: LLMRetryableError | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return await func()
        except LLMRetryableError as exc:
            last_error = exc
            if attempt >= max_attempts:
                break
            delay = _backoff_delay(
                attempt,
                initial_interval=initial_interval,
                backoff_factor=backoff_factor,
                jitter=jitter,
            )
            if on_retry is not None:
                on_retry(attempt, exc, delay)
            await asyncio.sleep(delay)
    # Exhausted: re-raise the last transient error (loop only breaks via that path).
    assert last_error is not None  # noqa: S101 — only reachable after an LLMRetryableError
    raise last_error


def _extract_trace_id(args: tuple[Any, ...]) -> str | None:
    """Best-effort pull the run's ``trace_id`` from a LangGraph node's state arg.

    LangGraph nodes are called ``(state) -> partial-state`` where ``state`` is a dict
    carrying ``trace_id``; the plain ``() -> T`` fake used in the unit test has no
    state, so this returns ``None`` (an ungrouped span / no-op).
    """
    if args and isinstance(args[0], dict):
        trace_id = args[0].get("trace_id")
        return str(trace_id) if trace_id is not None else None
    return None


def node_handler[**P, T](
    agent: str,
    node: str,
    *,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    initial_interval: float = DEFAULT_INITIAL_INTERVAL,
    backoff_factor: float = DEFAULT_BACKOFF_FACTOR,
    jitter: bool = DEFAULT_JITTER,
) -> Callable[[Callable[P, Awaitable[T]]], Callable[P, Awaitable[T]]]:
    """Decorate a node coroutine with logging, timing, and retry-with-backoff.

    The wrapped node gets, for free (Section 4.0):

    - an agent/node-bound structlog logger emitting ``node.start`` and
      ``node.end`` (with ``duration_ms``) — or ``node.error`` with the exception
      info on a terminal failure;
    - retry-with-backoff over its whole body via :func:`retry_with_backoff`
      (transient provider errors only; terminal/structured/other fail fast);
    - a ``node.retry`` log line on each backoff.

    It records **no** ``llm_calls`` row (the provider's recorder owns that per
    call, P2.4); this wrapper only times the node and lets the node thread its own
    :class:`~app.llm.provider.LLMCallContext` to the provider.

    The decorator is generic over the node signature, so it works for a LangGraph
    node ``(state) -> partial-state`` and for the plain ``() -> T`` fake used in
    the unit test alike.
    """

    def decorator(fn: Callable[P, Awaitable[T]]) -> Callable[P, Awaitable[T]]:
        @functools.wraps(fn)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            logger = bind_node_logger(agent, node)

            def _on_retry(attempt: int, error: LLMRetryableError, delay: float) -> None:
                logger.warning(
                    "node.retry",
                    attempt=attempt,
                    max_attempts=max_attempts,
                    delay_s=round(delay, 3),
                    status_code=getattr(error, "status_code", None),
                    error=str(error),
                )

            logger.info("node.start")
            started = perf_counter()
            try:
                result = await retry_with_backoff(
                    lambda: fn(*args, **kwargs),
                    max_attempts=max_attempts,
                    initial_interval=initial_interval,
                    backoff_factor=backoff_factor,
                    jitter=jitter,
                    on_retry=_on_retry,
                )
            except Exception as exc:
                duration_ms = int((perf_counter() - started) * 1000)
                logger.error(
                    "node.error",
                    duration_ms=duration_ms,
                    error_type=type(exc).__name__,
                    error=str(exc),
                )
                get_tracer().record_node(
                    agent=agent,
                    node=node,
                    trace_id=_extract_trace_id(args),
                    duration_ms=duration_ms,
                    status="error",
                    error=str(exc),
                )
                raise
            duration_ms = int((perf_counter() - started) * 1000)
            logger.info("node.end", duration_ms=duration_ms)
            get_tracer().record_node(
                agent=agent,
                node=node,
                trace_id=_extract_trace_id(args),
                duration_ms=duration_ms,
                status="ok",
            )
            return result

        return wrapper

    return decorator


def coerce_trace_id_to_uuid(trace_id: str) -> str:
    """Return a UUID string for ``trace_id`` (passthrough if already a UUID).

    A convenience so callers minting a non-UUID trace id (tests) still get a value
    that survives the ``llm_calls.trace_id`` uuid column. The provider's recorder
    does the authoritative coercion (``app.llm.provider._coerce_trace_id``); this
    mirror exists for state/log readability only.
    """
    import uuid

    try:
        return str(uuid.UUID(trace_id))
    except ValueError:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, trace_id))


__all__ = [
    "DEFAULT_MAX_ATTEMPTS",
    "DEFAULT_INITIAL_INTERVAL",
    "DEFAULT_BACKOFF_FACTOR",
    "DEFAULT_JITTER",
    "retry_with_backoff",
    "node_handler",
    "coerce_trace_id_to_uuid",
]
