"""Citation marker parsing, dense renumbering, persistence, and resolution.

This module owns the full citation lifecycle for §6.4 of the plan:

1. **Marker extraction + dense renumbering** (``extract_and_renumber``): given an
   answer text containing sparse ``[n]`` markers (1-based candidate indices) and the
   ordered list of retrieval candidates that the generator was shown, this function:

   - Scans the text for all distinct marker values that appear (e.g. ``{2, 5}``).
   - Drops evidence blocks that were never cited (§6.4.1: "unused evidence blocks are
     renumbered out before persistence").
   - Assigns dense new markers 1..k in order of *first appearance* in the text (so
     the first-cited chunk becomes ``[1]``, the second ``[2]``, etc.).
   - Rewrites the answer text with the new numbers.
   - Returns the ``(rewritten_text, list[CitationDraft])`` tuple.

   **Marker semantics (§6.4.1):** the generator is shown chunks labelled ``[1]..[8]``
   (the 1-based candidate-list index). The output markers therefore map directly to
   ``candidates[marker - 1]``; out-of-range or zero markers are silently dropped
   (§6.5.2: "Markers outside that range are stripped").

   **Repeated markers:** ``[2][5][2]`` references candidates 2 and 5; the repeated
   ``[2]`` produces one citation row (unique per chunk within a message), but both
   occurrences in the text are rewritten to the same dense marker.

2. **Persistence** (``persist_citations``): inserts one ``citations`` row per cited
   chunk, keyed by ``(chat_message_id, marker)``.  Idempotent by delete-then-insert
   for the owning message so a repair-loop re-call is safe.

3. **Resolution** (``resolve_citations``): joins ``citations`` → ``document_chunks``
   → ``documents`` for the API shape
   ``{marker, documentId, chunkId, title, url, publishedAt, quote}`` ordered by
   marker asc.

**Quote choice (§6.4.2):** For P3.5 the ``quote`` field is populated with the first
200 characters of the chunk's text, acting as the initial verbatim span.  The
``verify_citations`` node in P3.6 is responsible for tightening it to the exact
supporting sentence(s) before persistence; this default ensures a non-empty quote
satisfying the ``NOT NULL DEFAULT ''`` column constraint even if P3.6 bypasses the
module.  Callers that have the exact quoted span should pass it explicitly via the
``CitationDraft.quote`` field.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from sqlalchemy import delete, select
from sqlalchemy.orm import joinedload

from app.models.citation import Citation
from app.models.document import Document
from app.models.document_chunk import DocumentChunk

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from app.rag.retrieval import RetrievalCandidate

# ---------------------------------------------------------------------------
# §6.4.1 marker pattern — matches ``[n]`` where n ≥ 1.
# ---------------------------------------------------------------------------

_MARKER_RE = re.compile(r"\[(\d+)\]")

#: Default quote length when the caller does not supply a verbatim span (§6.4.2).
_QUOTE_SNIPPET_LENGTH = 200


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CitationDraft:
    """One resolved citation ready for persistence (pre-verify_citations).

    ``marker``     — the **dense** 1-based marker after renumbering.
    ``chunk_id``   — UUID of the cited ``document_chunks`` row.
    ``document_id``— UUID of the parent ``documents`` row.
    ``quote``      — verbatim supporting span (§6.4.2; defaults to first 200 chars of
                     chunk text when not supplied explicitly).
    """

    marker: int
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    quote: str = field(default="")


@dataclass(frozen=True, slots=True)
class ResolvedCitation:
    """Citation object shape returned by the API (§6.4.3 / §7.5).

    Field names are camelCase to match the JSON contract; the function returns
    Python dataclass instances that the FastAPI router serialises.

    ``marker``      — the dense ``[n]`` number rendered in the parent text.
    ``chunkId``     — UUID of the cited ``document_chunks`` row (``None`` when the
                      row has been deleted but the citation row survives via
                      ``ON DELETE SET NULL``).
    ``documentId``  — UUID of the parent ``documents`` row.
    ``title``       — ``documents.title``.
    ``url``         — ``documents.url`` (may be ``None`` for synthetic docs).
    ``publishedAt`` — ``documents.published_at`` as an ISO-8601 string (§7.5.2
                      ``citation.publishedAt``). ``documents.published_at`` is NOT
                      NULL, so this is always a real timestamp; an empty string is
                      only a belt-and-suspenders fallback for a missing value.
    ``quote``       — verbatim supporting span stored on the ``citations`` row.
    """

    marker: int
    chunkId: uuid.UUID | None  # noqa: N815  (camelCase per API contract)
    documentId: uuid.UUID  # noqa: N815
    title: str
    url: str | None
    publishedAt: str  # noqa: N815  (camelCase per API contract; ISO-8601)
    quote: str


# ---------------------------------------------------------------------------
# §6.4.1 — Marker extraction and dense renumbering
# ---------------------------------------------------------------------------


def extract_and_renumber(
    answer_text: str,
    candidates: list[RetrievalCandidate],
) -> tuple[str, list[CitationDraft]]:
    """Parse ``[n]`` markers in *answer_text*, renumber densely, return citation drafts.

    ``candidates`` is the 1-indexed list the generator was shown (index 0 = evidence
    block ``[1]``, index 1 = evidence block ``[2]``, …).  The function maps each
    marker to ``candidates[marker - 1]`` and silently drops:

    - Markers that are ≤ 0 or > ``len(candidates)`` (out-of-range, §6.5.2).
    - Candidates that appear in ``candidates`` but were never cited in the text
      ("unused evidence blocks", §6.4.1).

    Dense renumbering assigns new 1-based markers in order of *first appearance* of
    each **distinct** original marker in the text, so the first-cited chunk always
    becomes ``[1]``.

    Returns ``(rewritten_text, citation_drafts)`` where ``citation_drafts`` is
    ordered by the new dense marker and each chunk appears exactly once.  When the
    answer contains no valid markers the original text is returned unchanged and the
    draft list is empty.
    """
    if not answer_text or not candidates:
        return answer_text, []

    # --- Pass 1: collect distinct, valid original markers in first-appearance order.
    seen_original: dict[int, int] = {}  # original_marker -> new_dense_marker
    counter = 0
    for m in _MARKER_RE.finditer(answer_text):
        orig = int(m.group(1))
        if orig < 1 or orig > len(candidates):
            continue  # out-of-range: will be left as-is in the text (dropped)
        if orig not in seen_original:
            counter += 1
            seen_original[orig] = counter

    if not seen_original:
        return answer_text, []

    # --- Pass 2: rewrite the text (replace each [n] with its dense number or drop
    # out-of-range markers by leaving them as they are — §6.5.2 says "stripped",
    # but the spec for the rewriting step is about used markers; out-of-range ones
    # in the text are left unchanged since verify_citations strips them later).
    def _replace(m: re.Match[str]) -> str:
        orig = int(m.group(1))
        new = seen_original.get(orig)
        return f"[{new}]" if new is not None else m.group(0)

    rewritten = _MARKER_RE.sub(_replace, answer_text)

    # --- Build citation drafts ordered by new dense marker.
    drafts: list[CitationDraft] = []
    for orig_marker, new_marker in sorted(seen_original.items(), key=lambda x: x[1]):
        cand = candidates[orig_marker - 1]
        quote = cand.text[:_QUOTE_SNIPPET_LENGTH] if cand.text else ""
        drafts.append(
            CitationDraft(
                marker=new_marker,
                chunk_id=cand.chunk_id,
                document_id=cand.document_id,
                quote=quote,
            )
        )

    return rewritten, drafts


# ---------------------------------------------------------------------------
# §6.4.2 — Persistence
# ---------------------------------------------------------------------------


async def persist_citations(
    session: AsyncSession,
    chat_message_id: uuid.UUID,
    drafts: list[CitationDraft],
) -> None:
    """Insert ``citations`` rows linking *chat_message_id* to each cited chunk.

    **Idempotent by delete-then-insert**: all existing ``citations`` rows for the
    given ``chat_message_id`` are deleted before the new set is written.  This
    means a repair-loop re-call (§6.5.2) safely replaces the earlier (unverified)
    draft rows with the verified set without violating any unique constraint.

    Each row satisfies ``ck_citations_one_parent`` by setting *only*
    ``chat_message_id`` and leaving ``briefing_id``/``insight_id`` NULL.

    If ``drafts`` is empty, the existing rows are deleted and nothing is inserted
    (the message ends up citation-free — correct for a zero-evidence answer).
    """
    # Delete any stale rows for this message (idempotency — also correct on first
    # write since there are no existing rows to remove).
    await session.execute(delete(Citation).where(Citation.chat_message_id == chat_message_id))

    for draft in drafts:
        row = Citation(
            chat_message_id=chat_message_id,
            briefing_id=None,
            insight_id=None,
            document_id=draft.document_id,
            chunk_id=draft.chunk_id,
            marker=draft.marker,
            quote=draft.quote,
        )
        session.add(row)

    await session.flush()


# ---------------------------------------------------------------------------
# §6.4.3 — Resolution
# ---------------------------------------------------------------------------


async def resolve_citations(
    session: AsyncSession,
    chat_message_id: uuid.UUID,
) -> list[ResolvedCitation]:
    """Return ``[ResolvedCitation]`` for *chat_message_id*, ordered by marker asc.

    Joins ``citations`` → ``document_chunks`` (for chunk-level fields; left join so
    a chunk deleted after the citation was written still resolves at document level)
    → ``documents`` (for title + url + published_at).  The payload shape matches
    §6.4.3 / §7.5: ``{marker, chunkId, documentId, title, url, publishedAt, quote}``.
    """
    stmt = (
        select(Citation)
        .where(Citation.chat_message_id == chat_message_id)
        .options(
            joinedload(Citation.chunk),  # type: ignore[attr-defined]
            joinedload(Citation.document),  # type: ignore[attr-defined]
        )
        .order_by(Citation.marker)
    )
    result = await session.execute(stmt)
    rows = result.unique().scalars().all()

    resolved: list[ResolvedCitation] = []
    for row in rows:
        doc: Document | None = row.document  # type: ignore[attr-defined]
        chunk: DocumentChunk | None = row.chunk  # type: ignore[attr-defined]
        if doc is None:
            # document_id is NOT NULL with ON DELETE CASCADE, so a deleted document
            # also removes its citation rows — this guard is a belt-and-suspenders
            # defense against a read racing the cascade; normally unreachable.
            continue
        resolved.append(
            ResolvedCitation(
                marker=row.marker,
                chunkId=chunk.id if chunk is not None else None,
                documentId=row.document_id,
                title=doc.title,
                url=doc.url,
                # documents.published_at is NOT NULL; ``.isoformat()`` is safe. The
                # ``else ""`` guards only a (normally unreachable) missing value.
                publishedAt=doc.published_at.isoformat() if doc.published_at else "",
                quote=row.quote,
            )
        )

    return resolved


__all__ = [
    "CitationDraft",
    "ResolvedCitation",
    "extract_and_renumber",
    "persist_citations",
    "resolve_citations",
]
