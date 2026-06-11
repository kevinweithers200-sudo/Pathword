"""Unit tests for :meth:`OpenAIProvider.complete_stream` (pure unit — no DB/network).

Drives the REAL provider's streaming path with an INJECTED fake ``AsyncOpenAI``
client so the empty-stream guard, the ``finish_reason`` capture, and the
``finally``-records-exactly-one-row contract are actually executed (the
``FakeLLMProvider`` does not implement the provider-level guard, so a test that
drives the fake only ever exercises the agent backstop).

The fake models the OpenAI chat-completions streaming chunk shape the provider
reads: ``stream = await client.chat.completions.create(...)`` returns an
async-iterable of chunks; each content chunk has ``.usage is None`` and one
``.choices`` element carrying ``.delta.content`` + ``.finish_reason``; the
terminal usage-only chunk has an EMPTY ``.choices`` list and a ``.usage`` block
with ``.prompt_tokens`` / ``.completion_tokens`` / ``.total_tokens``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from types import SimpleNamespace

import pytest

from app.llm.models import ModelRole
from app.llm.openai_provider import OpenAIProvider
from app.llm.provider import (
    InMemoryLLMCallRecorder,
    LLMCallContext,
    LLMTerminalError,
)

_TRACE = "11111111-2222-3333-4444-555555555555"


def _ctx(agent: str, node: str) -> LLMCallContext:
    return LLMCallContext(trace_id=_TRACE, agent=agent, node=node)


def _content_chunk(content: str | None, finish_reason: str | None = None) -> SimpleNamespace:
    """A streaming content chunk: usage None, exactly one choice with a delta."""
    return SimpleNamespace(
        usage=None,
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(content=content),
                finish_reason=finish_reason,
            )
        ],
    )


def _usage_chunk(prompt_tokens: int, completion_tokens: int) -> SimpleNamespace:
    """The terminal usage-only chunk: empty choices, populated usage block."""
    return SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
        choices=[],
    )


class _FakeChatCompletions:
    """Stub of ``client.chat.completions`` whose ``create`` streams given chunks.

    ``create`` is ``async def`` returning an async-iterable (matching the
    provider's ``stream = await client.chat.completions.create(...)`` then
    ``async for chunk in stream``).
    """

    def __init__(self, chunks: list[SimpleNamespace], calls: list[dict]) -> None:
        self._chunks = chunks
        self._calls = calls

    async def create(self, **kwargs):  # type: ignore[no-untyped-def]
        self._calls.append(kwargs)

        async def _aiter() -> AsyncIterator[SimpleNamespace]:
            for chunk in self._chunks:
                yield chunk

        return _aiter()


class _FakeClient:
    def __init__(self, chunks: list[SimpleNamespace]) -> None:
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=_FakeChatCompletions(chunks, self.calls))


async def test_complete_stream_empty_stream_raises_and_records_once() -> None:
    """An all-empty stream raises LLMTerminalError yet still records exactly one row.

    Content chunks whose ``delta.content`` is ``None`` / ``""`` / whitespace plus a
    terminal ``finish_reason="length"`` chunk and a usage-only chunk → the guard
    fires on a stripped-empty accumulation, and the ``finally`` records the spent
    tokens as a single ``llm_calls`` row.
    """
    chunks = [
        _content_chunk(None),
        _content_chunk(""),
        _content_chunk("   "),
        _content_chunk(None, finish_reason="length"),
        _usage_chunk(prompt_tokens=200, completion_tokens=512),
    ]
    recorder = InMemoryLLMCallRecorder()
    client = _FakeClient(chunks)
    provider = OpenAIProvider(recorder=recorder, client=client)  # type: ignore[arg-type]

    with pytest.raises(LLMTerminalError):
        async for _ in provider.complete_stream(
            role=ModelRole.SYNTHESIS,
            system="s",
            prompt="p",
            ctx=_ctx("research_agent", "generate_with_citations"),
        ):
            pass

    # The finally clause ran exactly once despite the raise, attributing the spend.
    [rec] = recorder.records
    assert rec.model == "gpt-5"  # SYNTHESIS resolves to gpt-5
    assert rec.prompt_tokens == 200
    assert rec.completion_tokens == 512


async def test_complete_stream_happy_path_yields_deltas_and_records_once() -> None:
    """A non-empty stream yields each content delta (str) and records exactly one row."""
    chunks = [
        _content_chunk("Hello "),
        _content_chunk("world", finish_reason="stop"),
        _usage_chunk(prompt_tokens=120, completion_tokens=30),
    ]
    recorder = InMemoryLLMCallRecorder()
    client = _FakeClient(chunks)
    provider = OpenAIProvider(recorder=recorder, client=client)  # type: ignore[arg-type]

    deltas: list[str] = []
    async for delta in provider.complete_stream(
        role=ModelRole.SYNTHESIS,
        system="s",
        prompt="p",
        ctx=_ctx("research_agent", "generate_with_citations"),
    ):
        assert isinstance(delta, str)  # locks the str-delta contract
        deltas.append(delta)

    assert "".join(deltas) == "Hello world"
    # No literal model name passed by the caller — resolved from the role.
    assert client.calls[0]["model"] == "gpt-5"

    [rec] = recorder.records
    assert rec.model == "gpt-5"
    assert rec.prompt_tokens == 120
    assert rec.completion_tokens == 30
