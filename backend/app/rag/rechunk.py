"""Corpus re-chunk + re-embed migration helper (task P3.1).

A **chunk-only** re-process: re-runs the Section 6.1 chunker (now per-``doc_type``,
P3.1) over a processed document's ``raw_text``, re-embeds the new chunks via the
provider, and replaces its ``document_chunks`` — WITHOUT re-running the four
extraction calls or touching any extracted artifact.

Why a focused helper and not the full pipeline
----------------------------------------------
Document-level extraction (entities, topics, events, metadata, summary) runs on
the document TEXT, not on chunks (see ``ingestion_pipeline``'s enrichment nodes,
which read ``extracted_text`` — never ``chunks``). Changing the chunker therefore
cannot change any extraction output, so re-running the full 9-node graph would
re-spend the (~$2) gpt-5-mini extraction for an identical result. This helper does
ONLY the ``chunk`` + ``embed`` + ``persist_chunks`` slice of that graph, reusing
the exact same :func:`~app.rag.chunking.chunk_markdown`,
:func:`~app.rag.embeddings.embed_chunks`, and
:func:`~app.rag.embeddings.persist_chunks` the pipeline uses — so a re-chunked
document is byte-identical to what a full re-ingest would have produced for its
chunks, at embedding-only cost (~$0.05 for the 150-doc corpus, §6.2.4).

Idempotency & safety
--------------------
- ``persist_chunks`` is delete-existing-then-insert on ``document_id`` (§6.2.3), so
  re-running yields N rows, not 2N — safe to re-run.
- This helper writes ONLY ``document_chunks``. It never touches
  ``extracted_entities`` / ``document_topics`` / ``events`` / ``documents.summary``
  / ``documents.status`` — extraction is preserved exactly.
- The caller owns the transaction; :func:`rechunk_document` only ``flush``es (via
  ``persist_chunks``), so a batch driver can commit per document.

This module imports the provider **ABC** + the chunker/embeddings only — never the
OpenAI SDK and never a model-name literal (the model resolves inside the provider
via the registry), keeping the §3.7 model-literal lint confined to
``app/llm/models.py``.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import select

from app.agents.ingestion_pipeline import AGENT_NAME
from app.core.logging import get_logger
from app.llm.provider import LLMCallContext
from app.models.document import Document
from app.rag.chunking import chunk_markdown
from app.rag.embeddings import embed_chunks, persist_chunks

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from app.llm.provider import LLMProvider

logger = get_logger(__name__)

# The node name recorded on the ``llm_calls`` rows this helper's embeddings emit.
# Mirrors the pipeline's ``embed`` node so the re-chunk's telemetry is attributable
# to the same agent/node a normal ingest would have used.
_RECHUNK_NODE = "embed"


@dataclass(frozen=True, slots=True)
class RechunkResult:
    """Outcome of one :func:`rechunk_document` call."""

    document_id: uuid.UUID
    chunk_count: int


async def rechunk_document(
    provider: LLMProvider,
    session: AsyncSession,
    document: Document,
    *,
    trace_id: str,
) -> RechunkResult:
    """Re-chunk + re-embed one document, replacing its ``document_chunks``.

    Runs the §6.1 chunker over ``document.raw_text`` with the document's
    ``doc_type`` (so the §6.1.3 per-``doc_type`` rule applies), embeds the chunks
    via ``provider`` (the §6.2.2 title-prefixed input), and persists them with
    :func:`~app.rag.embeddings.persist_chunks` (delete-existing-then-insert). No
    extraction is touched. Returns the new chunk count.

    The caller owns the transaction (``commit``); this only flushes.
    """
    document_id = document.id
    chunks = chunk_markdown(
        document.raw_text,
        title=document.title,
        doc_type=document.doc_type,
    )
    ctx = LLMCallContext(trace_id=trace_id, agent=AGENT_NAME, node=_RECHUNK_NODE)
    embeddings = await embed_chunks(provider, chunks, title=document.title, ctx=ctx)
    chunk_count = await persist_chunks(session, document_id, chunks, embeddings)
    logger.info(
        "rechunk.document",
        document_id=str(document_id),
        doc_type=document.doc_type,
        chunks=chunk_count,
    )
    return RechunkResult(document_id=document_id, chunk_count=chunk_count)


async def iter_processed_documents(session: AsyncSession) -> list[Document]:
    """Return every ``status='processed'`` document, ordered by ``published_at``.

    The set the P3.1 corpus migration re-chunks. Ordering is deterministic so a
    progress log reads sensibly and a re-run processes documents in the same order.
    """
    result = await session.execute(
        select(Document)
        .where(Document.status == "processed")
        .order_by(Document.published_at, Document.id)
    )
    return list(result.scalars().all())


__all__ = [
    "RechunkResult",
    "rechunk_document",
    "iter_processed_documents",
]
