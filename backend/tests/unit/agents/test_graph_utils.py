"""Unit tests for ``app.agents.graph_utils`` — retry/backoff dispatch (P2.6).

Pure / offline: no DB, no LangGraph, no provider — the retry policy is exercised
with a plain async fake node so the dispatch logic (retry transient, fail-fast
terminal/structured/other) is asserted directly. ``asyncio.sleep`` is monkey-
patched to a no-op so the backoff schedule never actually sleeps.
"""

from __future__ import annotations

import pytest

from app.agents import graph_utils
from app.agents.graph_utils import node_handler, retry_with_backoff
from app.llm.provider import (
    LLMRetryableError,
    LLMTerminalError,
    StructuredOutputError,
)


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make backoff instantaneous so retry timing never slows the suite."""

    async def _instant(_delay: float) -> None:
        return None

    monkeypatch.setattr(graph_utils.asyncio, "sleep", _instant)


# ---------------------------------------------------------------------------
# retry_with_backoff — the core dispatch.
# ---------------------------------------------------------------------------


async def test_retryable_error_is_retried_then_succeeds() -> None:
    """An LLMRetryableError on the first two tries, success on the third."""
    calls = {"n": 0}

    async def flaky() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise LLMRetryableError("429 rate limit", status_code=429)
        return "ok"

    result = await retry_with_backoff(flaky, max_attempts=3)
    assert result == "ok"
    assert calls["n"] == 3  # retried twice, succeeded on the third attempt


async def test_retryable_error_exhausts_attempts_and_reraises() -> None:
    """If every attempt is transient, the last LLMRetryableError is re-raised."""
    calls = {"n": 0}

    async def always_429() -> str:
        calls["n"] += 1
        raise LLMRetryableError("still 429", status_code=429)

    with pytest.raises(LLMRetryableError):
        await retry_with_backoff(always_429, max_attempts=3)
    assert calls["n"] == 3  # exactly max_attempts tries, no more


async def test_terminal_error_is_not_retried() -> None:
    """An LLMTerminalError fails fast — exactly one attempt, no retry."""
    calls = {"n": 0}

    async def terminal() -> str:
        calls["n"] += 1
        raise LLMTerminalError("model_not_found", status_code=404)

    with pytest.raises(LLMTerminalError):
        await retry_with_backoff(terminal, max_attempts=3)
    assert calls["n"] == 1  # NOT retried


async def test_structured_output_error_is_not_retried() -> None:
    """A StructuredOutputError fails fast (a bare retry would not help)."""
    calls = {"n": 0}

    async def refusal() -> str:
        calls["n"] += 1
        raise StructuredOutputError("model refused")

    with pytest.raises(StructuredOutputError):
        await retry_with_backoff(refusal, max_attempts=3)
    assert calls["n"] == 1


async def test_non_provider_error_is_not_retried() -> None:
    """An unrelated exception propagates immediately without retry."""
    calls = {"n": 0}

    async def boom() -> str:
        calls["n"] += 1
        raise ValueError("bug")

    with pytest.raises(ValueError, match="bug"):
        await retry_with_backoff(boom, max_attempts=3)
    assert calls["n"] == 1


async def test_on_retry_hook_fires_once_per_backoff() -> None:
    """The on_retry hook is called before each backoff sleep (attempts-1 times)."""
    seen: list[int] = []

    async def flaky() -> str:
        if len(seen) < 2:
            raise LLMRetryableError("429")
        return "done"

    def _hook(attempt: int, _err: LLMRetryableError, _delay: float) -> None:
        seen.append(attempt)

    result = await retry_with_backoff(flaky, max_attempts=3, on_retry=_hook)
    assert result == "done"
    assert seen == [1, 2]  # one hook call per retry decision


# ---------------------------------------------------------------------------
# _backoff_delay — schedule shape (exponential, jitter bounds).
# ---------------------------------------------------------------------------


def test_backoff_delay_is_exponential_without_jitter() -> None:
    """Without jitter, delay = initial * factor**(attempt-1)."""
    d1 = graph_utils._backoff_delay(1, initial_interval=1.0, backoff_factor=2.0, jitter=False)
    d2 = graph_utils._backoff_delay(2, initial_interval=1.0, backoff_factor=2.0, jitter=False)
    d3 = graph_utils._backoff_delay(3, initial_interval=1.0, backoff_factor=2.0, jitter=False)
    assert (d1, d2, d3) == (1.0, 2.0, 4.0)


def test_backoff_delay_jitter_stays_in_bounds() -> None:
    """With jitter, the delay is in [0.5*base, base] and never negative."""
    for _ in range(50):
        d = graph_utils._backoff_delay(2, initial_interval=1.0, backoff_factor=2.0, jitter=True)
        assert 1.0 <= d <= 2.0  # base=2.0, jitter multiplier in [0.5, 1.0]


# ---------------------------------------------------------------------------
# node_handler — wraps a node with timing + retry; preserves the retry dispatch.
# ---------------------------------------------------------------------------


async def test_node_handler_retries_transient_and_returns_result() -> None:
    """The decorator threads retry-with-backoff through the wrapped node body."""
    calls = {"n": 0}

    @node_handler("ingestion_pipeline", "embed")
    async def node(state: dict[str, int]) -> dict[str, int]:
        calls["n"] += 1
        if calls["n"] < 2:
            raise LLMRetryableError("429")
        return {"value": state["value"] + 1}

    out = await node({"value": 41})
    assert out == {"value": 42}
    assert calls["n"] == 2  # one retry


async def test_node_handler_fails_fast_on_terminal() -> None:
    """A terminal error escapes the decorator immediately (caller decides routing)."""
    calls = {"n": 0}

    @node_handler("ingestion_pipeline", "extract_entities")
    async def node(_state: dict[str, int]) -> dict[str, int]:
        calls["n"] += 1
        raise LLMTerminalError("bad request", status_code=400)

    with pytest.raises(LLMTerminalError):
        await node({})
    assert calls["n"] == 1


def test_coerce_trace_id_passthrough_and_derivation() -> None:
    """A UUID string passes through; a non-UUID is mapped deterministically."""
    import uuid

    real = str(uuid.uuid4())
    assert graph_utils.coerce_trace_id_to_uuid(real) == real

    derived1 = graph_utils.coerce_trace_id_to_uuid("not-a-uuid")
    derived2 = graph_utils.coerce_trace_id_to_uuid("not-a-uuid")
    assert derived1 == derived2  # deterministic
    uuid.UUID(derived1)  # parses as a valid UUID
