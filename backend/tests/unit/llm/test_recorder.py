"""Unit tests for the recorder seam and the OpenAIProvider recording path.

Pure unit — no DB, no network. The OpenAI client is replaced by a stub so we can
prove ``OpenAIProvider`` resolves the model from the role, extracts usage,
computes cost from the price table, and records exactly one row — without
hitting the live API. The real-API behavior is covered separately by the
(unmarked-by-default) smoke.
"""

from __future__ import annotations

from decimal import Decimal
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from app.llm.models import ModelRole
from app.llm.openai_provider import OpenAIProvider
from app.llm.provider import (
    InMemoryLLMCallRecorder,
    LLMCallContext,
    LLMCallRecord,
    NullLLMCallRecorder,
    SqlAlchemyLLMCallRecorder,
    StructuredOutputError,
)

_TRACE = "11111111-2222-3333-4444-555555555555"


def _ctx(agent: str, node: str) -> LLMCallContext:
    return LLMCallContext(trace_id=_TRACE, agent=agent, node=node)


# ---------------------------------------------------------------------------
# Recorder seam.
# ---------------------------------------------------------------------------


async def test_in_memory_recorder_captures_all_fields() -> None:
    recorder = InMemoryLLMCallRecorder()
    rec = LLMCallRecord(
        trace_id=_TRACE,
        agent="ingestion_pipeline",
        node="extract_events",
        model="gpt-5-mini",
        prompt_tokens=1812,
        completion_tokens=384,
        cost_usd=0.001221,
        latency_ms=1840,
    )
    await recorder.record(rec)
    assert recorder.records == [rec]


async def test_null_recorder_is_noop() -> None:
    recorder = NullLLMCallRecorder()
    await recorder.record(
        LLMCallRecord(
            trace_id=_TRACE,
            agent="a",
            node="n",
            model="gpt-5",
            prompt_tokens=1,
            completion_tokens=1,
            cost_usd=0.0,
            latency_ms=1,
        )
    )  # must not raise


def test_sqlalchemy_recorder_requires_exactly_one_target() -> None:
    with pytest.raises(ValueError):
        SqlAlchemyLLMCallRecorder()  # neither sessionmaker nor session
    with pytest.raises(ValueError):
        SqlAlchemyLLMCallRecorder(sessionmaker=object(), session=object())  # type: ignore[arg-type]


def test_sqlalchemy_recorder_coerces_non_uuid_trace_id_deterministically() -> None:
    """A non-UUID trace_id is mapped (uuid5) to a stable UUID, never dropped."""
    import uuid

    recorder = SqlAlchemyLLMCallRecorder(session=SimpleNamespace())  # type: ignore[arg-type]

    def _rec(trace_id: str) -> LLMCallRecord:
        return LLMCallRecord(
            trace_id=trace_id,
            agent="a",
            node="n",
            model="gpt-5",
            prompt_tokens=1,
            completion_tokens=1,
            cost_usd=0.0,
            latency_ms=1,
        )

    row1 = recorder._to_orm(_rec("not-a-uuid"))
    row2 = recorder._to_orm(_rec("not-a-uuid"))
    # Always produces a real UUID (row is always writable) and is deterministic.
    assert isinstance(row1.trace_id, uuid.UUID)
    assert row1.trace_id == row2.trace_id
    # A different string maps to a different UUID.
    row3 = recorder._to_orm(_rec("a-different-string"))
    assert row3.trace_id != row1.trace_id
    # A valid UUID string is passed through unchanged.
    valid = recorder._to_orm(_rec(_TRACE))
    assert str(valid.trace_id) == _TRACE


def test_sqlalchemy_recorder_maps_record_to_orm_row() -> None:
    """_to_orm produces an LLMCall with cost quantized to Numeric(10,6)."""
    recorder = SqlAlchemyLLMCallRecorder(session=SimpleNamespace())  # type: ignore[arg-type]
    rec = LLMCallRecord(
        trace_id=_TRACE,
        agent="intelligence_agent",
        node="assess_impact",
        model="gpt-5",
        prompt_tokens=100,
        completion_tokens=50,
        cost_usd=0.0001234567,
        latency_ms=42,
    )
    row = recorder._to_orm(rec)
    assert str(row.trace_id) == _TRACE
    assert row.agent == "intelligence_agent"
    assert row.node == "assess_impact"
    assert row.model == "gpt-5"
    assert row.prompt_tokens == 100
    assert row.completion_tokens == 50
    assert row.latency_ms == 42
    # Numeric(10,6): quantized to 6 decimal places.
    assert row.cost_usd == Decimal("0.000123")


# ---------------------------------------------------------------------------
# OpenAIProvider recording path (stubbed client — no network).
# ---------------------------------------------------------------------------


class _StubChatCompletions:
    def __init__(self, recorder_hook: list[dict]) -> None:
        self._hook = recorder_hook

    async def create(self, **kwargs):  # type: ignore[no-untyped-def]
        self._hook.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="stub answer"))],
            usage=SimpleNamespace(prompt_tokens=120, completion_tokens=30, total_tokens=150),
        )

    async def parse(self, **kwargs):  # type: ignore[no-untyped-def]
        self._hook.append(kwargs)
        parsed = kwargs["response_format"].model_validate({"label": "ok"})
        return SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(refusal=None, parsed=parsed))
            ],
            usage=SimpleNamespace(prompt_tokens=80, completion_tokens=12, total_tokens=92),
        )


class _StubEmbeddings:
    async def create(self, **kwargs):  # type: ignore[no-untyped-def]
        texts = kwargs["input"]
        data = [
            SimpleNamespace(index=i, embedding=[0.0] * 1536) for i, _ in enumerate(texts)
        ]
        return SimpleNamespace(
            data=data, usage=SimpleNamespace(prompt_tokens=7, total_tokens=7)
        )


class _StubClient:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=_StubChatCompletions(self.calls))
        self.embeddings = _StubEmbeddings()


class _Label(BaseModel):
    label: str


async def test_openai_provider_complete_records_resolved_model_and_cost() -> None:
    recorder = InMemoryLLMCallRecorder()
    client = _StubClient()
    provider = OpenAIProvider(recorder=recorder, client=client)  # type: ignore[arg-type]

    out = await provider.complete(
        role=ModelRole.SYNTHESIS,
        system="s",
        prompt="p",
        ctx=_ctx("research_agent", "generate"),
    )
    assert out == "stub answer"
    # No literal model name passed by the caller — resolved from the role.
    assert client.calls[0]["model"] == "gpt-5"

    [rec] = recorder.records
    assert rec.model == "gpt-5"
    assert rec.prompt_tokens == 120
    assert rec.completion_tokens == 30
    # gpt-5: 120/1e6*1.25 + 30/1e6*10.00
    assert rec.cost_usd == pytest.approx(120 / 1e6 * 1.25 + 30 / 1e6 * 10.00)
    assert rec.latency_ms >= 0


async def test_openai_provider_structured_records_and_returns_parsed() -> None:
    recorder = InMemoryLLMCallRecorder()
    client = _StubClient()
    provider = OpenAIProvider(recorder=recorder, client=client)  # type: ignore[arg-type]

    obj = await provider.complete_structured(
        role=ModelRole.EXTRACTION,
        system="s",
        prompt="p",
        schema=_Label,
        ctx=_ctx("ingestion_pipeline", "extract_metadata"),
    )
    assert isinstance(obj, _Label)
    assert obj.label == "ok"
    assert client.calls[0]["model"] == "gpt-5-mini"
    [rec] = recorder.records
    assert rec.model == "gpt-5-mini"


async def test_openai_provider_structured_refusal_raises() -> None:
    """A refusal on the parsed message surfaces as StructuredOutputError."""

    class _RefusingChat(_StubChatCompletions):
        async def parse(self, **kwargs):  # type: ignore[no-untyped-def]
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(refusal="I can't do that", parsed=None)
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            )

    client = _StubClient()
    client.chat = SimpleNamespace(completions=_RefusingChat(client.calls))
    provider = OpenAIProvider(recorder=NullLLMCallRecorder(), client=client)  # type: ignore[arg-type]

    with pytest.raises(StructuredOutputError):
        await provider.complete_structured(
            role=ModelRole.EXTRACTION,
            system="s",
            prompt="p",
            schema=_Label,
            ctx=_ctx("a", "n"),
        )


async def test_openai_provider_embed_records_zero_completion_and_orders() -> None:
    recorder = InMemoryLLMCallRecorder()
    client = _StubClient()
    provider = OpenAIProvider(recorder=recorder, client=client)  # type: ignore[arg-type]

    vectors = await provider.embed(texts=["a", "b", "c"], ctx=_ctx("ingestion_pipeline", "embed"))
    assert len(vectors) == 3
    assert all(len(v) == 1536 for v in vectors)
    [rec] = recorder.records
    assert rec.model == "text-embedding-3-small"
    assert rec.completion_tokens == 0
    assert rec.prompt_tokens == 7
