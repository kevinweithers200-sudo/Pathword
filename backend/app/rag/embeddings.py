"""Batch embedding of chunks + idempotent persistence (Section 6.2).

Two deliberately **separable** concerns so P2.6's ``ingestion_pipeline`` ``embed``
node can compose them (compute vectors in one step, persist in another, with the
document-level status/error handling in between):

1. :func:`embed_chunks` — pure compute. Build the title-prefixed embedding
   inputs (Section 6.2.2), batch them ≤ :data:`EMBED_BATCH_SIZE` per
   ``provider.embed`` call (Section 6.2.1), and return one 1536-dim vector per
   chunk **in chunk order**. No DB.

2. :func:`persist_chunks` — DB write. Insert ``document_chunks`` rows
   (``chunk_index``, ``text``, ``token_count``, ``section_path``, ``embedding``)
   for one document, idempotently.

Idempotency model (Section 6.2.3)
---------------------------------
True re-embedding avoidance happens at the **document** level and is owned by the
ingestion pipeline (task P2.6), keyed on ``documents.content_hash``: if a
document already exists with ``status='processed'`` and an unchanged body, the
pipeline short-circuits and this module is never called (zero OpenAI calls on an
unchanged corpus). A *corrected* document (same URL, changed body) hashes
differently, so it is ingested as a new ``documents`` row rather than mutating the
original (``raw_text``/``content_hash`` are immutable in-DB). Linking the new row
to the one it replaces via ``supersedes_document_id`` is a future enhancement —
the ingestion pipeline does not populate that chain today.

Within a single document's persist, :func:`persist_chunks` is idempotent on
``(document_id, chunk_index)`` (the ``uq_document_chunks_document_id_chunk_index``
unique constraint from P1.5) via **delete-existing-then-insert** inside the
caller's transaction: re-running the persist for a document replaces its chunk
set rather than duplicating it (run twice → N rows, not 2N). This is the
correct, simple behaviour for a re-process of a ``failed`` document and keeps the
chunk set exactly consistent with the (possibly re-chunked) input.

This module imports the provider **ABC** and the ORM model only — never the
OpenAI SDK and never a model-name literal (the embedding model is resolved inside
the provider via the registry). It stays decoupled from any concrete provider so
``FakeLLMProvider`` is a drop-in for tests with no OpenAI spend.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import delete

from app.llm.models import EMBEDDING_DIMENSIONS, ModelRole
from app.models.document_chunk import DocumentChunk
from app.rag.chunking import Chunk, embedding_input

if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from app.llm.provider import LLMCallContext, LLMProvider

# Max inputs per embedding API call (Section 6.2.1: "batches of 100 inputs per
# API call"). Also the default ``batch_size`` of :func:`embed_chunks`.
EMBED_BATCH_SIZE = 100


def _batched(items: list[str], size: int) -> list[list[str]]:
    """Split ``items`` into consecutive batches of at most ``size`` (size ≥ 1)."""
    if size < 1:
        raise ValueError(f"batch_size must be >= 1, got {size}")
    return [items[i : i + size] for i in range(0, len(items), size)]


async def embed_chunks(
    provider: LLMProvider,
    chunks: list[Chunk],
    *,
    title: str,
    ctx: LLMCallContext,
    batch_size: int = EMBED_BATCH_SIZE,
) -> list[list[float]]:
    """Embed ``chunks`` and return their 1536-dim vectors in chunk order.

    Builds the Section 6.2.2 title-prefixed input for each chunk
    (:func:`app.rag.chunking.embedding_input`), sends them through
    ``provider.embed`` in batches of at most ``batch_size`` (≤ 100 per Section
    6.2.1), and concatenates the per-batch results back into one list aligned to
    ``chunks``.

    Each returned vector is asserted to have
    :data:`app.llm.models.EMBEDDING_DIMENSIONS` (1536) floats — a mismatch means
    the embedding model/registry drifted from the ``vector(1536)`` column and
    must fail loudly rather than persist a wrong-width vector.

    Provider failures propagate unchanged (``LLMRetryableError`` /
    ``LLMTerminalError``); the retry-with-backoff and document-status handling
    around them is P2.6's ``ingestion_pipeline`` responsibility (Section 6.2.1).
    Returns ``[]`` for an empty chunk list (no provider call).
    """
    if not chunks:
        return []

    inputs = [embedding_input(chunk, title) for chunk in chunks]

    vectors: list[list[float]] = []
    for batch in _batched(inputs, batch_size):
        batch_vectors = await provider.embed(texts=batch, ctx=ctx, role=ModelRole.EMBEDDING)
        vectors.extend(batch_vectors)

    if len(vectors) != len(chunks):
        raise ValueError(f"provider returned {len(vectors)} vectors for {len(chunks)} chunks")
    for i, vector in enumerate(vectors):
        if len(vector) != EMBEDDING_DIMENSIONS:
            raise ValueError(
                f"embedding {i} has {len(vector)} dims, expected {EMBEDDING_DIMENSIONS}"
            )
    return vectors


async def persist_chunks(
    session: AsyncSession,
    document_id: uuid.UUID,
    chunks: list[Chunk],
    embeddings: list[list[float]],
) -> int:
    """Insert ``document_chunks`` rows for ``document_id``; return the row count.

    Idempotent on ``(document_id, chunk_index)`` via delete-existing-then-insert
    inside the caller's transaction (see the module docstring): any pre-existing
    chunks for ``document_id`` are removed first, then the new set is inserted, so
    re-running yields N rows, not 2N. The caller owns the transaction boundary
    (``commit``/``rollback``); this function only ``flush``es so generated ids are
    populated without forcing a commit — letting P2.6 compose chunk + embed +
    extract writes into one unit of work.

    ``embeddings`` must align 1:1 with ``chunks`` (same length, same order);
    ``embeddings[i]`` is written to ``chunks[i]``. A length mismatch raises.
    Passing ``[]`` deletes any existing chunks for the document and inserts none.
    """
    if len(chunks) != len(embeddings):
        raise ValueError(
            f"chunks ({len(chunks)}) and embeddings ({len(embeddings)}) must be the same length"
        )

    # Delete-existing: makes re-persist replace rather than duplicate, satisfying
    # the (document_id, chunk_index) idempotency contract within the txn.
    await session.execute(delete(DocumentChunk).where(DocumentChunk.document_id == document_id))

    rows = [
        DocumentChunk(
            document_id=document_id,
            chunk_index=chunk.chunk_index,
            text=chunk.text,
            token_count=chunk.token_count,
            section_path=chunk.section_path,
            embedding=embedding,
        )
        for chunk, embedding in zip(chunks, embeddings, strict=True)
    ]
    session.add_all(rows)
    await session.flush()
    return len(rows)


__all__ = [
    "EMBED_BATCH_SIZE",
    "embed_chunks",
    "persist_chunks",
]
