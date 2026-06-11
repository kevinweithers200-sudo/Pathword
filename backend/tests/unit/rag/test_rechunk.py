"""Unit tests for the P3.1 corpus re-chunk helper (``app.rag.rechunk``).

The re-chunk is a **chunk-only** re-process: it must (a) replace a document's
``document_chunks`` with the output of the per-``doc_type`` chunker, (b) re-embed
via the provider, (c) be idempotent, and — the load-bearing safety property — (d)
NEVER touch any extracted artifact (entities/topics/events/summary). These tests
use the offline ``FakeLLMProvider`` (no OpenAI spend) and the transactional
``db_session`` fixture.
"""

from __future__ import annotations

import hashlib
import uuid
from datetime import UTC, datetime
from decimal import Decimal

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.extracted_entity import ExtractedEntity
from app.models.source import Source
from app.rag.rechunk import iter_processed_documents, rechunk_document
from tests.fakes.fake_provider import FakeLLMProvider

# A real earnings_call body: two speakers in Q&A, so the per-doc_type chunker
# produces speaker-turn section_paths the generic split would not.
_EARNINGS_BODY = (
    "# Acme Q1 2026 Earnings Call\n\n"
    "## Q&A\n\n"
    "**Jane Roe — Analyst:** What is the margin outlook for the next quarter?\n\n"
    "**John Doe — Chief Financial Officer:** We expect margins to expand on BaaS.\n"
)


async def _make_processed_doc(
    session: AsyncSession,
    *,
    doc_type: str = "earnings_call",
    body: str = _EARNINGS_BODY,
    summary: str = "Pre-existing summary that must survive re-chunk.",
) -> uuid.UUID:
    """Insert a ``status='processed'`` document with a summary; return its id."""
    source = Source(name=f"Src {uuid.uuid4()}", source_type="mock", source_key="mock")
    session.add(source)
    await session.flush()

    content_hash = hashlib.sha256(body.encode("utf-8")).hexdigest()
    document = Document(
        source_id=source.id,
        doc_type=doc_type,
        title="Acme Q1 2026 Earnings Call",
        published_at=datetime(2026, 1, 1, tzinfo=UTC),
        raw_text=body,
        summary=summary,
        content_hash=content_hash,
        status="processed",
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


async def test_rechunk_replaces_chunks_with_doc_type_aware_split(
    db_session: AsyncSession,
) -> None:
    """rechunk_document writes per-doc_type chunks for an earnings call.

    With greedy cross-unit packing (§6.1.3 architect's resolution), the two SHORT
    speaker turns pack into ONE chunk labelled by the LEADING speaker (Jane Roe) —
    not two tiny per-speaker chunks. The chunk still carries the §6.1.3 speaker
    suffix on its section_path (proving the doc_type-aware detection ran) and a
    provider embedding.
    """
    document_id = await _make_processed_doc(db_session)
    document = await db_session.get(Document, document_id)
    assert document is not None

    provider = FakeLLMProvider()
    result = await rechunk_document(provider, db_session, document, trace_id=str(uuid.uuid4()))
    await db_session.flush()

    assert result.chunk_count >= 1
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
    paths = {r.section_path for r in rows}
    # The two short turns pack together; the chunk is labelled by the LEADING
    # speaker (Jane Roe) — the §6.1.3 earnings_call suffix on section_path.
    assert "Acme Q1 2026 Earnings Call > Q&A > Jane Roe — Analyst" in paths
    # John's turn packed into the same chunk (no separate John-suffixed path).
    assert "Acme Q1 2026 Earnings Call > Q&A > John Doe — Chief Financial Officer" not in paths
    all_text = "\n".join(r.text for r in rows)
    assert "What is the margin outlook" in all_text  # Jane's turn present
    assert "margins to expand on BaaS" in all_text  # John's turn packed in too
    # Every chunk carries a 1536-dim embedding from the provider.
    assert all(len(list(r.embedding)) == 1536 for r in rows)


async def test_rechunk_preserves_extraction(db_session: AsyncSession) -> None:
    """The load-bearing safety property: re-chunk must NOT touch extraction.

    Seed an entity + a summary, re-chunk, and assert both survive byte-for-byte and
    the entity row count is unchanged (the re-chunk writes only document_chunks).
    """
    document_id = await _make_processed_doc(db_session, summary="KEEP ME")
    # Seed an extracted entity for the document.
    entity = ExtractedEntity(
        document_id=document_id,
        entity_type="company",
        name="Acme",
        normalized_name="acme",
        confidence=Decimal("0.900"),
        mention_count=3,
    )
    db_session.add(entity)
    await db_session.flush()
    entity_id = entity.id

    document = await db_session.get(Document, document_id)
    assert document is not None
    provider = FakeLLMProvider()
    await rechunk_document(provider, db_session, document, trace_id=str(uuid.uuid4()))
    await db_session.flush()

    # Summary untouched.
    refreshed = await db_session.get(Document, document_id)
    assert refreshed is not None
    assert refreshed.summary == "KEEP ME"
    assert refreshed.status == "processed"

    # Entity untouched — same row, same count.
    entity_count = (
        await db_session.execute(
            select(func.count())
            .select_from(ExtractedEntity)
            .where(ExtractedEntity.document_id == document_id)
        )
    ).scalar_one()
    assert entity_count == 1
    still_there = await db_session.get(ExtractedEntity, entity_id)
    assert still_there is not None
    assert still_there.normalized_name == "acme"


async def test_rechunk_is_idempotent(db_session: AsyncSession) -> None:
    """Re-running the re-chunk yields N chunks, not 2N (delete-then-insert)."""
    document_id = await _make_processed_doc(db_session)
    document = await db_session.get(Document, document_id)
    assert document is not None
    provider = FakeLLMProvider()

    first = await rechunk_document(provider, db_session, document, trace_id=str(uuid.uuid4()))
    await db_session.flush()
    second = await rechunk_document(provider, db_session, document, trace_id=str(uuid.uuid4()))
    await db_session.flush()

    assert first.chunk_count == second.chunk_count
    assert await _count_chunks(db_session, document_id) == first.chunk_count  # not doubled


async def test_iter_processed_documents_only_returns_processed(
    db_session: AsyncSession,
) -> None:
    """The migration's document set excludes non-processed rows."""
    processed_id = await _make_processed_doc(db_session)

    # A pending doc must be excluded.
    source = Source(name=f"Src {uuid.uuid4()}", source_type="mock", source_key="mock")
    db_session.add(source)
    await db_session.flush()
    pending = Document(
        source_id=source.id,
        doc_type="press_release",
        title="Pending Doc",
        published_at=datetime(2026, 2, 1, tzinfo=UTC),
        raw_text="# Pending\n\nBody.",
        content_hash=hashlib.sha256(b"pending").hexdigest(),
        status="pending",
    )
    db_session.add(pending)
    await db_session.flush()

    docs = await iter_processed_documents(db_session)
    ids = {d.id for d in docs}
    assert processed_id in ids
    assert pending.id not in ids
    assert all(d.status == "processed" for d in docs)
