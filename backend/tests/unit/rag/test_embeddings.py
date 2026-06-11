"""Unit tests for batch embedding + idempotent persistence (P2.5, Section 6.2).

Two halves:

- **Pure / offline** (``FakeLLMProvider``, no DB): ``embed_chunks`` returns
  1536-dim vectors in chunk order and batches inputs at ≤ 100 per provider call.
  An *instrumented* fake records the size of every ``embed`` batch so the
  ≤-100 contract (Section 6.2.1) is asserted directly.
- **DB-backed** (``db_session`` fixture): ``persist_chunks`` writes N
  ``document_chunks`` rows and is idempotent — running it twice for the same
  document yields N rows, not 2N (the ``(document_id, chunk_index)`` contract).
"""

from __future__ import annotations

import hashlib
import uuid
from datetime import UTC, datetime

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.llm.models import EMBEDDING_DIMENSIONS, ModelRole
from app.llm.provider import InMemoryLLMCallRecorder, LLMCallContext
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.source import Source
from app.rag.chunking import Chunk
from app.rag.embeddings import EMBED_BATCH_SIZE, embed_chunks, persist_chunks
from tests.fakes.fake_provider import FakeLLMProvider


def _ctx() -> LLMCallContext:
    return LLMCallContext(trace_id=str(uuid.uuid4()), agent="ingestion_pipeline", node="embed")


def _chunk(i: int, text: str = "some chunk body text") -> Chunk:
    return Chunk(chunk_index=i, text=text, token_count=4, section_path="Doc > Sec")


# ---------------------------------------------------------------------------
# Instrumented fake — records every embed batch size.
# ---------------------------------------------------------------------------


class _RecordingFakeProvider(FakeLLMProvider):
    """``FakeLLMProvider`` that records the length of each ``embed`` batch."""

    def __init__(self) -> None:
        super().__init__()
        self.batch_sizes: list[int] = []

    async def embed(
        self,
        *,
        texts: list[str],
        ctx: LLMCallContext,
        role: ModelRole = ModelRole.EMBEDDING,
    ) -> list[list[float]]:
        self.batch_sizes.append(len(texts))
        return await super().embed(texts=texts, ctx=ctx, role=role)


# ---------------------------------------------------------------------------
# embed_chunks — vectors, order, dims, batching.
# ---------------------------------------------------------------------------


async def test_embed_chunks_returns_1536_dim_vectors_in_order() -> None:
    provider = FakeLLMProvider()
    chunks = [_chunk(i, text=f"distinct chunk text {i}") for i in range(5)]
    vectors = await embed_chunks(provider, chunks, title="My Doc", ctx=_ctx())

    assert len(vectors) == len(chunks)
    for v in vectors:
        assert len(v) == EMBEDDING_DIMENSIONS == 1536

    # Order is preserved: the fake is deterministic on its input string, so each
    # chunk's vector must equal a direct embed of that chunk's embedding input.
    from app.rag.chunking import embedding_input

    direct = await provider.embed(texts=[embedding_input(c, "My Doc") for c in chunks], ctx=_ctx())
    assert vectors == direct


async def test_embed_chunks_batches_at_most_100() -> None:
    provider = _RecordingFakeProvider()
    chunks = [_chunk(i, text=f"chunk {i}") for i in range(250)]
    vectors = await embed_chunks(provider, chunks, title="Big", ctx=_ctx())

    assert len(vectors) == 250
    # 250 inputs at the default batch size of 100 → batches [100, 100, 50].
    assert provider.batch_sizes == [100, 100, 50]
    assert all(size <= EMBED_BATCH_SIZE for size in provider.batch_sizes)
    assert all(size <= 100 for size in provider.batch_sizes)


async def test_embed_chunks_respects_custom_batch_size() -> None:
    provider = _RecordingFakeProvider()
    chunks = [_chunk(i) for i in range(10)]
    await embed_chunks(provider, chunks, title="T", ctx=_ctx(), batch_size=3)
    assert provider.batch_sizes == [3, 3, 3, 1]


async def test_embed_chunks_empty_makes_no_provider_call() -> None:
    provider = _RecordingFakeProvider()
    vectors = await embed_chunks(provider, [], title="T", ctx=_ctx())
    assert vectors == []
    assert provider.batch_sizes == []


async def test_embed_chunks_records_one_llm_call_per_batch() -> None:
    """Each batch is one provider.embed call → one recorded llm_calls row."""
    recorder = InMemoryLLMCallRecorder()
    provider = FakeLLMProvider(recorder=recorder)
    chunks = [_chunk(i) for i in range(150)]
    await embed_chunks(provider, chunks, title="T", ctx=_ctx())
    # 150 inputs / 100 → 2 batches → 2 records, both for the embedding model.
    assert len(recorder.records) == 2
    assert all(r.completion_tokens == 0 for r in recorder.records)


# ---------------------------------------------------------------------------
# persist_chunks — DB rows + idempotency (needs db_session).
# ---------------------------------------------------------------------------


async def _make_document(session: AsyncSession) -> uuid.UUID:
    """Insert a minimal ``sources`` + ``documents`` row; return the document id."""
    source = Source(name=f"Test Source {uuid.uuid4()}", source_type="mock", source_key="mock")
    session.add(source)
    await session.flush()

    raw = "# Doc\n\nBody."
    content_hash = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    document = Document(
        source_id=source.id,
        doc_type="press_release",
        title="Test Doc",
        published_at=datetime(2026, 1, 1, tzinfo=UTC),
        raw_text=raw,
        content_hash=content_hash,
    )
    session.add(document)
    await session.flush()
    return document.id


async def _count_chunks(session: AsyncSession, document_id: uuid.UUID) -> int:
    result = await session.execute(
        select(func.count())
        .select_from(DocumentChunk)
        .where(DocumentChunk.document_id == document_id)
    )
    return int(result.scalar_one())


async def test_persist_chunks_writes_n_rows(db_session: AsyncSession) -> None:
    document_id = await _make_document(db_session)
    chunks = [_chunk(i, text=f"body {i}") for i in range(3)]
    provider = FakeLLMProvider()
    vectors = await embed_chunks(provider, chunks, title="Test Doc", ctx=_ctx())

    n = await persist_chunks(db_session, document_id, chunks, vectors)
    assert n == 3
    assert await _count_chunks(db_session, document_id) == 3

    # Columns landed correctly.
    rows = (
        (
            await db_session.execute(
                select(DocumentChunk)
                .where(DocumentChunk.document_id == document_id)
                .order_by(DocumentChunk.chunk_index)
            )
        )
        .scalars()
        .all()
    )
    assert [r.chunk_index for r in rows] == [0, 1, 2]
    assert [r.text for r in rows] == ["body 0", "body 1", "body 2"]
    assert all(r.section_path == "Doc > Sec" for r in rows)
    assert all(r.token_count == 4 for r in rows)
    assert all(len(list(r.embedding)) == EMBEDDING_DIMENSIONS for r in rows)


async def test_persist_chunks_is_idempotent(db_session: AsyncSession) -> None:
    """Running persist twice yields N rows (not 2N) — (document_id, chunk_index)."""
    document_id = await _make_document(db_session)
    chunks = [_chunk(i, text=f"body {i}") for i in range(4)]
    provider = FakeLLMProvider()
    vectors = await embed_chunks(provider, chunks, title="Test Doc", ctx=_ctx())

    first = await persist_chunks(db_session, document_id, chunks, vectors)
    second = await persist_chunks(db_session, document_id, chunks, vectors)

    assert first == 4
    assert second == 4
    assert await _count_chunks(db_session, document_id) == 4  # NOT 8


async def test_persist_chunks_replaces_on_rechunk(db_session: AsyncSession) -> None:
    """A re-persist with a different chunk set replaces the old set entirely."""
    document_id = await _make_document(db_session)
    provider = FakeLLMProvider()

    first_chunks = [_chunk(i, text=f"old {i}") for i in range(5)]
    first_vectors = await embed_chunks(provider, first_chunks, title="T", ctx=_ctx())
    await persist_chunks(db_session, document_id, first_chunks, first_vectors)
    assert await _count_chunks(db_session, document_id) == 5

    # Re-chunk to fewer chunks; persist must drop the stale ones.
    new_chunks = [_chunk(i, text=f"new {i}") for i in range(2)]
    new_vectors = await embed_chunks(provider, new_chunks, title="T", ctx=_ctx())
    await persist_chunks(db_session, document_id, new_chunks, new_vectors)

    assert await _count_chunks(db_session, document_id) == 2
    texts = (
        (
            await db_session.execute(
                select(DocumentChunk.text)
                .where(DocumentChunk.document_id == document_id)
                .order_by(DocumentChunk.chunk_index)
            )
        )
        .scalars()
        .all()
    )
    assert texts == ["new 0", "new 1"]


async def test_persist_chunks_length_mismatch_raises(db_session: AsyncSession) -> None:
    document_id = await _make_document(db_session)
    chunks = [_chunk(i) for i in range(3)]
    with pytest.raises(ValueError, match="same length"):
        await persist_chunks(db_session, document_id, chunks, [[0.0] * EMBEDDING_DIMENSIONS])


async def test_embed_chunks_rejects_wrong_dim_vectors() -> None:
    """A provider returning a non-1536 vector fails loudly (column-width guard)."""

    class _BadDimProvider(FakeLLMProvider):
        async def embed(
            self,
            *,
            texts: list[str],
            ctx: LLMCallContext,
            role: ModelRole = ModelRole.EMBEDDING,
        ) -> list[list[float]]:
            return [[0.0, 1.0, 2.0] for _ in texts]  # wrong width

    provider = _BadDimProvider()
    chunks = [_chunk(0)]
    with pytest.raises(ValueError, match="dims"):
        await embed_chunks(provider, chunks, title="T", ctx=_ctx())
