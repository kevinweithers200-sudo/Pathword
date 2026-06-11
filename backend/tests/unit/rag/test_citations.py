"""Unit tests for the P3.5 citation layer (app/rag/citations.py).

Covers four concerns matching the task verification criteria:

1. **Renumbering** — sparse markers in an answer text are densely renumbered to 1..n
   in first-appearance order; unused evidence blocks are dropped; the mapping
   marker→chunk is correct; the answer text is rewritten.

2. **Edge cases** — zero citations, out-of-range/invalid markers, repeated markers.

3. **Resolver payload shape** — DB test using ``db_session`` / ``pathword_test``:
   seed a chat session + message + document chunks/documents, persist citations via
   ``persist_citations``, then ``resolve_citations`` → assert exact
   ``{marker, documentId, chunkId, title, url, quote}`` shape, ordering, and that
   every row is linked to the owning ``chat_messages`` row.

4. **Persisted citations rows** — the verify criterion: after ``persist_citations``
   the ``citations`` table contains the expected rows (one per cited chunk, correct
   marker and quote).

Pure renumbering tests (1 + 2) are offline — no DB, no LLM.
DB tests (3 + 4) use the ``db_session`` / ``db_connection`` fixtures from
``tests/conftest.py`` against the migrated ``pathword_test`` database.
"""

from __future__ import annotations

import hashlib
import uuid
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.chat import ChatMessage, ChatSession
from app.models.citation import Citation
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.source import Source
from app.models.user import User
from app.rag.citations import (
    _QUOTE_SNIPPET_LENGTH,
    CitationDraft,
    ResolvedCitation,
    extract_and_renumber,
    persist_citations,
    resolve_citations,
)
from app.rag.retrieval import RetrievalCandidate

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _candidate(
    *,
    chunk_id: uuid.UUID | None = None,
    document_id: uuid.UUID | None = None,
    text: str = "Some chunk text.",
) -> RetrievalCandidate:
    """Minimal RetrievalCandidate for renumbering tests (no DB needed)."""
    return RetrievalCandidate(
        chunk_id=chunk_id or uuid.uuid4(),
        document_id=document_id or uuid.uuid4(),
        text=text,
        chunk_index=0,
        section_path="Body",
        doc_type="press_release",
        title="Doc title",
        url=None,
        published_at=datetime(2026, 1, 1),
        competitor_id=None,
        competitor_name=None,
        rrf_score=0.5,
        vector_rank=1,
        fts_rank=None,
        distance=0.2,
        fts_rank_score=None,
    )


# ---------------------------------------------------------------------------
# 1. Renumbering — core §6.4.1 rule
# ---------------------------------------------------------------------------


def test_renumber_sparse_markers_to_dense() -> None:
    """Markers [2][5][2] with 5 candidates → dense [1][2][1]; candidates 1,3,4 dropped.

    First appearance order: 2 → new [1], 5 → new [2].
    Repeated [2] becomes the same new [1] both times.
    """
    cands = [_candidate() for _ in range(5)]
    answer = "Claim A [2]. Claim B [5]. Claim C [2]."

    text_out, drafts = extract_and_renumber(answer, cands)

    assert text_out == "Claim A [1]. Claim B [2]. Claim C [1]."
    assert len(drafts) == 2
    # Draft 1 → was candidate 2 (0-index 1).
    assert drafts[0].marker == 1
    assert drafts[0].chunk_id == cands[1].chunk_id
    assert drafts[0].document_id == cands[1].document_id
    # Draft 2 → was candidate 5 (0-index 4).
    assert drafts[1].marker == 2
    assert drafts[1].chunk_id == cands[4].chunk_id
    assert drafts[1].document_id == cands[4].document_id


def test_renumber_preserves_first_appearance_order() -> None:
    """When markers appear as [3][1][3][2], dense order follows first-occurrence: 3→1, 1→2, 2→3."""
    cands = [_candidate() for _ in range(3)]
    answer = "A [3]. B [1]. C [3]. D [2]."

    text_out, drafts = extract_and_renumber(answer, cands)

    assert text_out == "A [1]. B [2]. C [1]. D [3]."
    assert len(drafts) == 3
    assert drafts[0].chunk_id == cands[2].chunk_id  # original [3]
    assert drafts[1].chunk_id == cands[0].chunk_id  # original [1]
    assert drafts[2].chunk_id == cands[1].chunk_id  # original [2]


def test_renumber_unused_candidates_dropped() -> None:
    """Only candidate 1 is cited; candidates 2-5 are unused and absent from drafts."""
    cands = [_candidate() for _ in range(5)]
    answer = "Only the first source [1]."

    text_out, drafts = extract_and_renumber(answer, cands)

    assert text_out == "Only the first source [1]."
    assert len(drafts) == 1
    assert drafts[0].marker == 1
    assert drafts[0].chunk_id == cands[0].chunk_id


def test_renumber_all_candidates_cited_dense() -> None:
    """When all candidates are cited in order, output is the same as input."""
    cands = [_candidate() for _ in range(3)]
    answer = "A [1]. B [2]. C [3]."

    text_out, drafts = extract_and_renumber(answer, cands)

    assert text_out == "A [1]. B [2]. C [3]."
    assert len(drafts) == 3
    assert [d.marker for d in drafts] == [1, 2, 3]


# ---------------------------------------------------------------------------
# 2. Edge cases
# ---------------------------------------------------------------------------


def test_no_markers_returns_unchanged_text_and_empty_drafts() -> None:
    """An answer with zero [n] markers → text unchanged, draft list empty."""
    cands = [_candidate() for _ in range(3)]
    answer = "No citations here at all."

    text_out, drafts = extract_and_renumber(answer, cands)

    assert text_out == "No citations here at all."
    assert drafts == []


def test_empty_answer_text_returns_empty() -> None:
    """Empty string input → empty string + empty drafts."""
    cands = [_candidate()]
    text_out, drafts = extract_and_renumber("", cands)
    assert text_out == ""
    assert drafts == []


def test_empty_candidates_list_returns_unchanged() -> None:
    """No candidates → no renumbering possible; text returned unchanged."""
    text_out, drafts = extract_and_renumber("Claim [1].", [])
    assert text_out == "Claim [1]."
    assert drafts == []


def test_out_of_range_marker_is_left_as_is_no_draft() -> None:
    """[9] when only 3 candidates → left unchanged in text, NO draft produced.

    §6.5.2: "Markers outside that range are stripped" — they stay in the text
    unchanged here (verify_citations in P3.6 will strip them from sentences).
    """
    cands = [_candidate() for _ in range(3)]
    answer = "Claim [9] here."

    text_out, drafts = extract_and_renumber(answer, cands)

    # No valid marker → unchanged text, no drafts.
    assert text_out == "Claim [9] here."
    assert drafts == []


def test_zero_marker_is_treated_as_out_of_range() -> None:
    """[0] is always invalid (markers are 1-based per §6.4.1)."""
    cands = [_candidate()]
    text_out, drafts = extract_and_renumber("Claim [0].", cands)
    assert text_out == "Claim [0]."
    assert drafts == []


def test_mixed_valid_and_out_of_range_markers() -> None:
    """[1] is valid; [99] is out of range — only [1] is cited, [99] left as-is."""
    cands = [_candidate()]
    answer = "Valid [1]. Invalid [99]."

    text_out, drafts = extract_and_renumber(answer, cands)

    # [1] → renumbered to [1] (still 1, only one valid marker); [99] untouched.
    assert text_out == "Valid [1]. Invalid [99]."
    assert len(drafts) == 1
    assert drafts[0].marker == 1


def test_repeated_marker_produces_single_draft() -> None:
    """The same candidate cited three times → ONE draft, all occurrences rewritten."""
    cands = [_candidate() for _ in range(3)]
    answer = "A [2] then [2] then [2]."

    text_out, drafts = extract_and_renumber(answer, cands)

    assert text_out == "A [1] then [1] then [1]."
    assert len(drafts) == 1
    assert drafts[0].chunk_id == cands[1].chunk_id


def test_quote_is_first_n_chars_of_chunk_text() -> None:
    """Quote defaults to the first ``_QUOTE_SNIPPET_LENGTH`` chars of chunk text."""
    long_text = "X" * 500
    cand = _candidate(text=long_text)
    _, drafts = extract_and_renumber("[1].", [cand])
    assert drafts[0].quote == long_text[:_QUOTE_SNIPPET_LENGTH]


def test_quote_is_full_text_when_shorter_than_limit() -> None:
    """Short chunk text → quote equals the full text."""
    short_text = "Short text."
    cand = _candidate(text=short_text)
    _, drafts = extract_and_renumber("[1].", [cand])
    assert drafts[0].quote == short_text


# ---------------------------------------------------------------------------
# DB-backed tests — use ``pathword_test`` via the standard fixtures.
#
# We seed: source → document × 2 → document_chunk × 2, user → chat_session →
# chat_message, then call persist_citations + resolve_citations.
# ---------------------------------------------------------------------------


async def _seed_prereqs(
    session: AsyncSession,
) -> tuple[User, ChatSession, ChatMessage, Document, Document, DocumentChunk, DocumentChunk]:
    """Insert minimal rows required by FK constraints for citation tests."""
    # Source (required by Document.source_id FK).
    source = Source(name=f"test-source-{uuid.uuid4()}", source_key="mock")
    session.add(source)
    await session.flush()

    # Two documents (one per citation).
    doc1 = Document(
        source_id=source.id,
        doc_type="press_release",
        title="Marqeta Launches RiskPilot",
        url="https://mock.pathword.local/marqeta/riskpilot",
        published_at=datetime(2026, 4, 12),
        raw_text="RiskPilot applies transaction-level models.",
        content_hash=hashlib.sha256(b"doc1").hexdigest(),
        status="processed",
    )
    doc2 = Document(
        source_id=source.id,
        doc_type="news_article",
        title="Stripe Enters Lending",
        url=None,
        published_at=datetime(2026, 3, 1),
        raw_text="Stripe announced a new lending product.",
        content_hash=hashlib.sha256(b"doc2").hexdigest(),
        status="processed",
    )
    session.add(doc1)
    session.add(doc2)
    await session.flush()

    # One chunk per document.
    chunk1 = DocumentChunk(
        document_id=doc1.id,
        chunk_index=0,
        text="RiskPilot applies transaction-level models to flag card fraud.",
        token_count=12,
    )
    chunk2 = DocumentChunk(
        document_id=doc2.id,
        chunk_index=0,
        text="Stripe announced a new lending product for SMBs.",
        token_count=10,
    )
    session.add(chunk1)
    session.add(chunk2)
    await session.flush()

    # User → chat session → chat message.
    user = User(
        email=f"test-{uuid.uuid4()}@example.com",
        password_hash="$2b$12$fakehash",
        full_name="Test User",
    )
    session.add(user)
    await session.flush()

    chat_session = ChatSession(
        user_id=user.id,
        langgraph_thread_id=str(uuid.uuid4()),
    )
    session.add(chat_session)
    await session.flush()

    message = ChatMessage(
        session_id=chat_session.id,
        role="assistant",
        content="Marqeta launched RiskPilot [1]. Stripe is entering lending [2].",
    )
    session.add(message)
    await session.flush()

    return user, chat_session, message, doc1, doc2, chunk1, chunk2


async def test_persist_citations_inserts_correct_rows(db_session: AsyncSession) -> None:
    """``persist_citations`` inserts one citations row per draft linked to the message.

    Verifies:
    - Correct ``marker``, ``chunk_id``, ``document_id``, ``quote``.
    - ``chat_message_id`` links to the owning message row.
    - ``briefing_id`` and ``insight_id`` are NULL (chat parent only).
    """
    _user, _sess, message, doc1, doc2, chunk1, chunk2 = await _seed_prereqs(db_session)

    drafts = [
        CitationDraft(
            marker=1,
            chunk_id=chunk1.id,
            document_id=doc1.id,
            quote="RiskPilot applies transaction-level models to flag card fraud.",
        ),
        CitationDraft(
            marker=2,
            chunk_id=chunk2.id,
            document_id=doc2.id,
            quote="Stripe announced a new lending product for SMBs.",
        ),
    ]

    await persist_citations(db_session, message.id, drafts)
    await db_session.flush()

    rows = (
        (
            await db_session.execute(
                select(Citation)
                .where(Citation.chat_message_id == message.id)
                .order_by(Citation.marker)
            )
        )
        .scalars()
        .all()
    )

    assert len(rows) == 2

    r1, r2 = rows
    # Row 1.
    assert r1.chat_message_id == message.id
    assert r1.briefing_id is None
    assert r1.insight_id is None
    assert r1.marker == 1
    assert r1.chunk_id == chunk1.id
    assert r1.document_id == doc1.id
    assert r1.quote == "RiskPilot applies transaction-level models to flag card fraud."

    # Row 2.
    assert r2.chat_message_id == message.id
    assert r2.marker == 2
    assert r2.chunk_id == chunk2.id
    assert r2.document_id == doc2.id
    assert r2.quote == "Stripe announced a new lending product for SMBs."


async def test_persist_citations_is_idempotent(db_session: AsyncSession) -> None:
    """Calling ``persist_citations`` twice replaces the first set; no duplicate rows."""
    _user, _sess, message, doc1, doc2, chunk1, chunk2 = await _seed_prereqs(db_session)

    draft1 = CitationDraft(marker=1, chunk_id=chunk1.id, document_id=doc1.id, quote="first pass")
    await persist_citations(db_session, message.id, [draft1])
    await db_session.flush()

    # Second call with different drafts (simulates a repair loop).
    draft2 = CitationDraft(marker=1, chunk_id=chunk2.id, document_id=doc2.id, quote="second pass")
    await persist_citations(db_session, message.id, [draft2])
    await db_session.flush()

    rows = (
        (await db_session.execute(select(Citation).where(Citation.chat_message_id == message.id)))
        .scalars()
        .all()
    )

    assert len(rows) == 1
    assert rows[0].quote == "second pass"
    assert rows[0].chunk_id == chunk2.id


async def test_persist_citations_empty_drafts_clears_rows(db_session: AsyncSession) -> None:
    """Calling ``persist_citations`` with an empty list removes all existing rows."""
    _user, _sess, message, doc1, _doc2, chunk1, _chunk2 = await _seed_prereqs(db_session)

    draft = CitationDraft(marker=1, chunk_id=chunk1.id, document_id=doc1.id, quote="to be cleared")
    await persist_citations(db_session, message.id, [draft])
    await db_session.flush()

    # Clear.
    await persist_citations(db_session, message.id, [])
    await db_session.flush()

    rows = (
        (await db_session.execute(select(Citation).where(Citation.chat_message_id == message.id)))
        .scalars()
        .all()
    )

    assert rows == []


async def test_resolve_citations_returns_correct_shape_and_order(
    db_session: AsyncSession,
) -> None:
    """``resolve_citations`` returns ``[ResolvedCitation]`` ordered by marker asc.

    Verifies the exact §6.4.3 / §7.5 payload fields:
    ``{marker, documentId, chunkId, title, url, publishedAt, quote}``
    and that both rows are linked to the owning chat_message.
    """
    _user, _sess, message, doc1, doc2, chunk1, chunk2 = await _seed_prereqs(db_session)

    drafts = [
        CitationDraft(
            marker=1,
            chunk_id=chunk1.id,
            document_id=doc1.id,
            quote="RiskPilot applies models.",
        ),
        CitationDraft(
            marker=2,
            chunk_id=chunk2.id,
            document_id=doc2.id,
            quote="Stripe lending.",
        ),
    ]
    await persist_citations(db_session, message.id, drafts)
    await db_session.flush()

    resolved = await resolve_citations(db_session, message.id)

    assert len(resolved) == 2

    # All items are ResolvedCitation.
    for item in resolved:
        assert isinstance(item, ResolvedCitation)

    c1, c2 = resolved

    # --- Marker 1 (doc1 / chunk1).
    assert c1.marker == 1
    assert c1.documentId == doc1.id
    assert c1.chunkId == chunk1.id
    assert c1.title == "Marqeta Launches RiskPilot"
    assert c1.url == "https://mock.pathword.local/marqeta/riskpilot"
    # publishedAt is the document's published_at as an ISO-8601 string (§7.5.2).
    assert c1.publishedAt == doc1.published_at.isoformat()
    assert c1.quote == "RiskPilot applies models."

    # --- Marker 2 (doc2 / chunk2).
    assert c2.marker == 2
    assert c2.documentId == doc2.id
    assert c2.chunkId == chunk2.id
    assert c2.title == "Stripe Enters Lending"
    assert c2.url is None  # doc2 has no URL
    assert c2.publishedAt == doc2.published_at.isoformat()
    assert c2.quote == "Stripe lending."


async def test_resolve_citations_ordered_by_marker(db_session: AsyncSession) -> None:
    """Resolver returns citations in marker-ascending order regardless of insert order."""
    _user, _sess, message, doc1, doc2, chunk1, chunk2 = await _seed_prereqs(db_session)

    # Insert in reverse marker order.
    drafts = [
        CitationDraft(marker=2, chunk_id=chunk2.id, document_id=doc2.id, quote="second"),
        CitationDraft(marker=1, chunk_id=chunk1.id, document_id=doc1.id, quote="first"),
    ]
    await persist_citations(db_session, message.id, drafts)
    await db_session.flush()

    resolved = await resolve_citations(db_session, message.id)

    assert [r.marker for r in resolved] == [1, 2]


async def test_resolve_citations_empty_for_unknown_message(db_session: AsyncSession) -> None:
    """Resolving against a message that has no citation rows returns an empty list."""
    resolved = await resolve_citations(db_session, uuid.uuid4())
    assert resolved == []


async def test_full_roundtrip_extract_persist_resolve(db_session: AsyncSession) -> None:
    """End-to-end: extract_and_renumber → persist_citations → resolve_citations.

    Simulates the research_agent path: an answer with sparse markers [2][5] is
    renumbered to [1][2], persisted, and resolved back into the API shape.
    """
    _user, _sess, message, doc1, doc2, chunk1, chunk2 = await _seed_prereqs(db_session)

    # Build candidates list — 5 candidates; only 2 and 5 are cited.
    cands = [
        _candidate(chunk_id=uuid.uuid4(), document_id=uuid.uuid4()),  # 1 — unused
        _candidate(
            chunk_id=chunk1.id,
            document_id=doc1.id,
            text=chunk1.text,
        ),  # 2 — cited
        _candidate(chunk_id=uuid.uuid4(), document_id=uuid.uuid4()),  # 3 — unused
        _candidate(chunk_id=uuid.uuid4(), document_id=uuid.uuid4()),  # 4 — unused
        _candidate(
            chunk_id=chunk2.id,
            document_id=doc2.id,
            text=chunk2.text,
        ),  # 5 — cited
    ]

    answer = "Marqeta launched RiskPilot [2]. Stripe is entering lending [5]."
    rewritten, drafts = extract_and_renumber(answer, cands)

    assert rewritten == "Marqeta launched RiskPilot [1]. Stripe is entering lending [2]."
    assert len(drafts) == 2
    assert drafts[0].chunk_id == chunk1.id
    assert drafts[1].chunk_id == chunk2.id

    # Update message content to match the rewritten text.
    message.content = rewritten

    await persist_citations(db_session, message.id, drafts)
    await db_session.flush()

    resolved = await resolve_citations(db_session, message.id)

    assert len(resolved) == 2
    assert resolved[0].marker == 1
    assert resolved[0].chunkId == chunk1.id
    assert resolved[0].documentId == doc1.id
    assert resolved[0].title == "Marqeta Launches RiskPilot"
    assert resolved[1].marker == 2
    assert resolved[1].chunkId == chunk2.id
    assert resolved[1].documentId == doc2.id
    assert resolved[1].title == "Stripe Enters Lending"
