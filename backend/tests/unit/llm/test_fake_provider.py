"""Unit tests for :class:`FakeLLMProvider` (pure unit — no DB, no OpenAI).

Covers the drop-in contract: canned completions, schema-validated structured
output, deterministic pseudo-embeddings, the scripted-failure hook, and that
every call records a row through the injected recorder.
"""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from app.llm.models import EMBEDDING_DIMENSIONS, ModelRole
from app.llm.provider import (
    InMemoryLLMCallRecorder,
    LLMCallContext,
    LLMProvider,
    LLMRetryableError,
    LLMTerminalError,
    StructuredOutputError,
)
from tests.fakes.fake_provider import FakeLLMProvider, FixtureNotFoundError


def _ctx(agent: str, node: str) -> LLMCallContext:
    return LLMCallContext(trace_id="00000000-0000-0000-0000-000000000001", agent=agent, node=node)


# A schema matching the ingestion_pipeline::extract_metadata fixture payload
# (app/schemas/extraction.py MetadataExtraction shape).
class ExtractMetadata(BaseModel):
    summary: str
    language: str
    normalized_title: str | None = None
    competitor_name: str | None = None


def test_fake_is_a_provider() -> None:
    """It is a real LLMProvider subclass (drop-in for the OpenAI provider)."""
    assert isinstance(FakeLLMProvider(), LLMProvider)


async def test_complete_returns_canned_text() -> None:
    fake = FakeLLMProvider()
    out = await fake.complete(
        role=ModelRole.SYNTHESIS,
        system="sys",
        prompt="hi",
        ctx=_ctx("research_agent", "generate"),
    )
    assert "Acme Corp" in out


async def test_complete_structured_returns_typed_schema_instance() -> None:
    fake = FakeLLMProvider()
    obj = await fake.complete_structured(
        role=ModelRole.EXTRACTION,
        system="sys",
        prompt="extract",
        schema=ExtractMetadata,
        ctx=_ctx("ingestion_pipeline", "extract_metadata"),
    )
    assert isinstance(obj, ExtractMetadata)
    assert obj.competitor_name == "Marqeta"
    assert obj.language == "en"


async def test_complete_structured_rejects_payload_that_violates_schema() -> None:
    """A canned payload missing required fields raises StructuredOutputError."""

    class Strict(BaseModel):
        required_field_that_is_absent: int

    fake = FakeLLMProvider()
    with pytest.raises(StructuredOutputError):
        await fake.complete_structured(
            role=ModelRole.EXTRACTION,
            system="sys",
            prompt="x",
            schema=Strict,
            ctx=_ctx("ingestion_pipeline", "extract_metadata"),
        )


async def test_embed_is_deterministic_and_1536_dim() -> None:
    fake = FakeLLMProvider()
    ctx = _ctx("ingestion_pipeline", "embed")
    [v1] = await fake.embed(texts=["hello world"], ctx=ctx)
    [v2] = await fake.embed(texts=["hello world"], ctx=ctx)
    assert len(v1) == EMBEDDING_DIMENSIONS
    assert v1 == v2  # same input -> identical vector


async def test_embed_different_inputs_differ_and_are_normalized() -> None:
    fake = FakeLLMProvider()
    ctx = _ctx("ingestion_pipeline", "embed")
    v_a, v_b = await fake.embed(texts=["alpha", "beta"], ctx=ctx)
    assert v_a != v_b
    # L2-normalized: norm ~= 1.0.
    for vec in (v_a, v_b):
        norm_sq = sum(c * c for c in vec)
        assert norm_sq == pytest.approx(1.0, abs=1e-9)


async def test_embed_preserves_input_order_for_batches() -> None:
    fake = FakeLLMProvider()
    ctx = _ctx("ingestion_pipeline", "embed")
    batched = await fake.embed(texts=["alpha", "beta"], ctx=ctx)
    [single_a] = await fake.embed(texts=["alpha"], ctx=ctx)
    [single_b] = await fake.embed(texts=["beta"], ctx=ctx)
    assert batched[0] == single_a
    assert batched[1] == single_b


async def test_fail_on_complete_raises() -> None:
    fake = FakeLLMProvider(fail_on={("research_agent", "generate")})
    with pytest.raises(RuntimeError):
        await fake.complete(
            role=ModelRole.SYNTHESIS,
            system="s",
            prompt="p",
            ctx=_ctx("research_agent", "generate"),
        )


async def test_fail_on_structured_raises_structured_output_error() -> None:
    fake = FakeLLMProvider(fail_on={("ingestion_pipeline", "extract_metadata")})
    with pytest.raises(StructuredOutputError):
        await fake.complete_structured(
            role=ModelRole.EXTRACTION,
            system="s",
            prompt="p",
            schema=ExtractMetadata,
            ctx=_ctx("ingestion_pipeline", "extract_metadata"),
        )


async def test_fail_with_injects_retryable_error_on_complete() -> None:
    """fail_with raises the injected type so P2.6 can drive the retry branch."""
    fake = FakeLLMProvider(fail_with={("research_agent", "generate"): LLMRetryableError})
    with pytest.raises(LLMRetryableError):
        await fake.complete(
            role=ModelRole.SYNTHESIS,
            system="s",
            prompt="p",
            ctx=_ctx("research_agent", "generate"),
        )


async def test_fail_with_injects_terminal_error_on_structured() -> None:
    """fail_with raises the injected type on complete_structured too."""
    fake = FakeLLMProvider(fail_with={("ingestion_pipeline", "extract_metadata"): LLMTerminalError})
    with pytest.raises(LLMTerminalError):
        await fake.complete_structured(
            role=ModelRole.EXTRACTION,
            system="s",
            prompt="p",
            schema=ExtractMetadata,
            ctx=_ctx("ingestion_pipeline", "extract_metadata"),
        )


async def test_fail_with_injects_structured_output_error() -> None:
    fake = FakeLLMProvider(
        fail_with={("ingestion_pipeline", "extract_metadata"): StructuredOutputError}
    )
    with pytest.raises(StructuredOutputError):
        await fake.complete_structured(
            role=ModelRole.EXTRACTION,
            system="s",
            prompt="p",
            schema=ExtractMetadata,
            ctx=_ctx("ingestion_pipeline", "extract_metadata"),
        )


async def test_fail_with_injects_on_embed() -> None:
    fake = FakeLLMProvider(fail_with={("ingestion_pipeline", "embed"): LLMRetryableError})
    with pytest.raises(LLMRetryableError):
        await fake.embed(texts=["x"], ctx=_ctx("ingestion_pipeline", "embed"))


async def test_fail_with_only_affects_matching_node() -> None:
    """A node not in fail_with behaves normally (happy path still works)."""
    fake = FakeLLMProvider(fail_with={("research_agent", "other_node"): LLMTerminalError})
    out = await fake.complete(
        role=ModelRole.SYNTHESIS,
        system="s",
        prompt="p",
        ctx=_ctx("research_agent", "generate"),
    )
    assert "Acme Corp" in out


async def test_missing_fixture_raises_clear_error() -> None:
    fake = FakeLLMProvider()
    with pytest.raises(FixtureNotFoundError):
        await fake.complete(
            role=ModelRole.SYNTHESIS,
            system="s",
            prompt="p",
            ctx=_ctx("unknown_agent", "unknown_node"),
        )


async def test_calls_record_through_injected_recorder() -> None:
    """Each provider method records exactly one row with the right attribution."""
    recorder = InMemoryLLMCallRecorder()
    fake = FakeLLMProvider(recorder=recorder)

    await fake.complete(
        role=ModelRole.SYNTHESIS,
        system="s",
        prompt="p",
        ctx=_ctx("research_agent", "generate"),
    )
    await fake.embed(texts=["x"], ctx=_ctx("ingestion_pipeline", "embed"))

    assert len(recorder.records) == 2
    complete_rec, embed_rec = recorder.records

    assert complete_rec.agent == "research_agent"
    assert complete_rec.node == "generate"
    assert complete_rec.model == "gpt-5"  # SYNTHESIS resolves to gpt-5
    assert complete_rec.completion_tokens > 0

    assert embed_rec.model == "text-embedding-3-small"
    assert embed_rec.completion_tokens == 0  # embeddings have no completion tokens
    assert embed_rec.cost_usd >= 0.0
