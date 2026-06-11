"""Integration tests for the ``ingestion_pipeline`` LangGraph agent (P2.6).

Runs the full 9-node pipeline end-to-end against the dockerized ``pathword_test``
Postgres (the ``db_session`` fixture) with :class:`~tests.fakes.fake_provider.FakeLLMProvider`
— no OpenAI spend. The fake supplies schema-valid canned extraction payloads
keyed by ``(ingestion_pipeline, <node>)`` (``backend/tests/fixtures/llm/structured.json``)
and SHA-256-derived 1536-dim embeddings, so the whole pipeline is deterministic
and offline.

Coverage:
- **happy path** — 3 RawDocuments through the pipeline; asserts rows in
  ``documents`` (status='processed'), ``document_chunks`` (count>0, embeddings
  non-null), ``extracted_entities``, ``document_topics`` (topic_ids in the seeded
  10), and ``events`` (valid event_type/confidence).
- **partial success** — ``extract_entities`` fails terminally; the doc still
  reaches ``status='processed'`` with chunks + topics + events but zero entities,
  with the failure noted in the result errors.
- **structural failure** — ``embed`` fails; the doc ends ``status='failed'`` with
  no chunks, and the error is recorded on ``documents.error_detail``.
- **idempotency** — re-running on an already-processed doc is a no-op (status
  preserved, no duplicate rows).

All marked ``@pytest.mark.integration`` (needs the test DB).
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime

import pytest
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
)

import app.agents.ingestion_pipeline as pipeline_mod
from app.agents.ingestion_pipeline import (
    EXTRACTION_MAX_TOKENS,
    compute_content_hash,
    run_ingestion,
)
from app.ingestion.connectors.base import RawDocument
from app.llm.provider import (
    InMemoryLLMCallRecorder,
    LLMTerminalError,
)
from app.models.competitor import Competitor
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.event import Event
from app.models.extracted_entity import ExtractedEntity
from app.models.source import Source
from app.models.topic import DocumentTopic, Topic
from tests.fakes.fake_provider import FakeLLMProvider

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Fixtures / builders.
# ---------------------------------------------------------------------------

_BODY_MARQETA = """\
# Marqeta Launches FlowEdge, an AI Toolkit

*By Yara Brandt — Ledger & Loom*

Marqeta began offering FlowEdge, real-time AI scoring that adapts to spending
patterns. The initiative touches several of Marqeta's priorities, spanning AI,
Lending and Fraud Detection.

## Background

Industry watchers see AI as a battleground, and an in-house large-language-model
assistant for support agents is Marqeta's answer. The development puts Marqeta in
closer competition with rivals pursuing transaction-level fraud-detection suites.

## Lending

Marqeta has been expanding its Lending capabilities, most recently with instant
credit lines for small-business customers. The company said it cut settlement
times by 21% over the period. This is synthetic demonstration content.
"""

_BODY_STRIPE = """\
# Stripe Unveils DriftSuite, a BaaS Toolkit

*By Castlegate Wire*

Stripe announced DriftSuite, an embedded-finance toolkit for banking-as-a-service
partners. The launch broadens Stripe's Payments and Embedded Finance reach.

## Details

The toolkit bundles card issuing, ledgering, and a partner dashboard. Early
adopters began piloting the capability this quarter. This is synthetic
demonstration content.
"""

_BODY_CROSSRIVER = """\
# OCC Approves Cross River Charter Amendment

*By The Regulatory Record*

The OCC approved an amendment to Cross River Bank's charter permitting expanded
BaaS lending programs. The approval is dated in the filing.

## Scope

The amended charter permits expanded embedded-finance lending under federal
oversight. This is synthetic demonstration content.
"""


def _raw_doc(
    *,
    external_id: str,
    title: str,
    body: str,
    doc_type: str = "news_article",
    competitor_name: str | None = None,
    published_at: datetime | None = None,
) -> RawDocument:
    return RawDocument(
        external_id=external_id,
        doc_type=doc_type,  # type: ignore[arg-type]
        source_name="Test Feed",
        title=title,
        url=f"https://mock.pathword.local/{external_id}",
        published_at=published_at or datetime(2025, 12, 10, 16, 0, tzinfo=UTC),
        competitor_name=competitor_name,
        body_markdown=body,
        is_synthetic=True,
    )


def _three_docs() -> list[RawDocument]:
    return [
        _raw_doc(
            external_id="doc-it-0001",
            title="Marqeta Launches FlowEdge, an AI Toolkit",
            body=_BODY_MARQETA,
            doc_type="news_article",
            competitor_name="Marqeta",
        ),
        _raw_doc(
            external_id="doc-it-0002",
            title="Stripe Unveils DriftSuite, a BaaS Toolkit",
            body=_BODY_STRIPE,
            doc_type="product_launch",
            competitor_name="Stripe",
        ),
        _raw_doc(
            external_id="doc-it-0003",
            title="OCC Approves Cross River Charter Amendment",
            body=_BODY_CROSSRIVER,
            doc_type="regulatory_announcement",
            competitor_name="Cross River",
        ),
    ]


async def _make_source(session: AsyncSession) -> uuid.UUID:
    source = Source(name=f"Test Source {uuid.uuid4()}", source_type="mock", source_key="mock")
    session.add(source)
    await session.flush()
    return source.id


async def _seed_marqeta(session: AsyncSession) -> uuid.UUID:
    """Seed the Marqeta competitor so competitor_id resolution has a target."""
    comp = Competitor(name="Marqeta", slug="marqeta", aliases=[])
    session.add(comp)
    await session.flush()
    return comp.id


async def _count(session: AsyncSession, model: type, document_id: uuid.UUID) -> int:
    result = await session.execute(
        select(func.count()).select_from(model).where(model.document_id == document_id)
    )
    return int(result.scalar_one())


# ---------------------------------------------------------------------------
# Happy path — 3 docs, every artifact table populated, status='processed'.
# ---------------------------------------------------------------------------


async def test_pipeline_ingests_three_docs_full_artifacts(db_session: AsyncSession) -> None:
    source_id = await _make_source(db_session)
    competitor_id = await _seed_marqeta(db_session)
    recorder = InMemoryLLMCallRecorder()
    provider = FakeLLMProvider(recorder=recorder)

    results = []
    for doc in _three_docs():
        result = await run_ingestion(provider, db_session, doc, source_id=source_id)
        results.append(result)

    # Every doc processed with non-empty artifacts.
    for result in results:
        assert result.status == "processed", result.errors
        assert result.document_id is not None
        assert result.chunk_count > 0
        assert result.entity_count > 0
        assert result.topic_count > 0
        assert result.event_count > 0
        assert result.errors == []

    # Spot-check the first doc's rows directly in the DB.
    doc_id = results[0].document_id
    assert doc_id is not None

    document = await db_session.get(Document, doc_id)
    assert document is not None
    assert document.status == "processed"
    assert document.summary is not None and len(document.summary) > 0
    assert document.language == "en"
    # Marqeta was named in metadata and seeded -> competitor_id resolved.
    assert document.competitor_id == competitor_id

    # Chunks: count>0, every embedding non-null and 1536-dim.
    chunks = (
        (
            await db_session.execute(
                select(DocumentChunk)
                .where(DocumentChunk.document_id == doc_id)
                .order_by(DocumentChunk.chunk_index)
            )
        )
        .scalars()
        .all()
    )
    assert len(chunks) > 0
    assert all(c.embedding is not None for c in chunks)
    assert all(len(list(c.embedding)) == 1536 for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))

    # Entities: rows exist; confidence in [0,1]; normalized_name lowercased.
    entities = (
        (
            await db_session.execute(
                select(ExtractedEntity).where(ExtractedEntity.document_id == doc_id)
            )
        )
        .scalars()
        .all()
    )
    assert len(entities) > 0
    assert all(0 <= float(e.confidence) <= 1 for e in entities)
    assert all(e.normalized_name == e.normalized_name.lower() for e in entities)

    # Topics: every topic_id is one of the seeded 10; confidence in [0,1].
    seeded_topic_ids = {t.id for t in (await db_session.execute(select(Topic))).scalars().all()}
    doc_topics = (
        (await db_session.execute(select(DocumentTopic).where(DocumentTopic.document_id == doc_id)))
        .scalars()
        .all()
    )
    assert len(doc_topics) > 0
    assert all(dt.topic_id in seeded_topic_ids for dt in doc_topics)
    assert all(0 <= float(dt.confidence) <= 1 for dt in doc_topics)

    # Events: valid event_type, confidence in [0,1], payload carries schema_version.
    valid_event_types = {
        "product_launch",
        "acquisition",
        "partnership",
        "charter_approval",
        "ai_announcement",
        "funding",
        "regulatory_action",
        "executive_change",
        "market_entry",
    }
    events = (
        (await db_session.execute(select(Event).where(Event.document_id == doc_id))).scalars().all()
    )
    assert len(events) > 0
    for ev in events:
        assert ev.event_type in valid_event_types
        assert 0 <= float(ev.confidence) <= 1
        assert ev.payload.get("schema_version") == "1.0"

    # llm_calls recorded: 4 structured extraction calls + >=1 embed batch per doc.
    ingestion_records = [r for r in recorder.records if r.agent == "ingestion_pipeline"]
    nodes_called = {r.node for r in ingestion_records}
    expected_nodes = {
        "extract_metadata",
        "extract_entities",
        "classify_topics",
        "extract_events",
        "embed",
    }
    assert expected_nodes <= nodes_called


async def test_pipeline_topic_threshold_drops_low_confidence(db_session: AsyncSession) -> None:
    """The 0.42 'Payments' assignment in the fixture is dropped (< 0.5)."""
    source_id = await _make_source(db_session)
    provider = FakeLLMProvider()
    doc = _three_docs()[0]
    result = await run_ingestion(provider, db_session, doc, source_id=source_id)

    assert result.status == "processed"
    # Fixture has 4 topics but one (Payments, 0.42) is sub-threshold -> 3 persisted.
    assert result.topic_count == 3
    topics = (
        (
            await db_session.execute(
                select(Topic.name)
                .join(DocumentTopic, DocumentTopic.topic_id == Topic.id)
                .where(DocumentTopic.document_id == result.document_id)
            )
        )
        .scalars()
        .all()
    )
    assert "Payments" not in topics
    assert set(topics) == {"AI", "Lending", "Fraud Detection"}


# ---------------------------------------------------------------------------
# Partial success — a failed enrichment node does not fail the document.
# ---------------------------------------------------------------------------


async def test_partial_success_entity_failure_still_processed(db_session: AsyncSession) -> None:
    """extract_entities fails terminally -> doc still 'processed', no entities."""
    source_id = await _make_source(db_session)
    provider = FakeLLMProvider(
        fail_with={("ingestion_pipeline", "extract_entities"): LLMTerminalError}
    )
    doc = _three_docs()[0]

    result = await run_ingestion(provider, db_session, doc, source_id=source_id)

    assert result.status == "processed"
    assert result.document_id is not None
    # Chunks + topics + events still landed; entities did not.
    assert result.chunk_count > 0
    assert result.topic_count > 0
    assert result.event_count > 0
    assert result.entity_count == 0
    assert await _count(db_session, ExtractedEntity, result.document_id) == 0

    # The failure is noted on exactly the enrichment node that failed.
    assert any(e["node"] == "extract_entities" for e in result.errors)
    assert all(e["error_type"] == "permanent" for e in result.errors)

    document = await db_session.get(Document, result.document_id)
    assert document is not None
    assert document.status == "processed"


async def test_partial_success_topic_failure_still_processed(db_session: AsyncSession) -> None:
    """A failed classify_topics leaves the doc processed with zero topics."""
    source_id = await _make_source(db_session)
    provider = FakeLLMProvider(
        fail_with={("ingestion_pipeline", "classify_topics"): LLMTerminalError}
    )
    doc = _three_docs()[0]

    result = await run_ingestion(provider, db_session, doc, source_id=source_id)

    assert result.status == "processed"
    assert result.topic_count == 0
    assert result.chunk_count > 0
    assert result.entity_count > 0
    assert any(e["node"] == "classify_topics" for e in result.errors)


# ---------------------------------------------------------------------------
# Structural failure — embed fails -> status='failed', no chunks.
# ---------------------------------------------------------------------------


async def test_structural_failure_embed_marks_document_failed(db_session: AsyncSession) -> None:
    """embed fails -> document ends 'failed' with the error on error_detail."""
    source_id = await _make_source(db_session)
    provider = FakeLLMProvider(fail_on={("ingestion_pipeline", "embed")})
    doc = _three_docs()[0]

    result = await run_ingestion(provider, db_session, doc, source_id=source_id)

    assert result.status == "failed"
    assert result.document_id is not None
    # No artifacts persisted on a structural failure.
    assert result.chunk_count == 0
    assert result.entity_count == 0
    assert result.topic_count == 0
    assert result.event_count == 0

    document = await db_session.get(Document, result.document_id)
    assert document is not None
    assert document.status == "failed"
    assert document.error_detail is not None
    assert "embed" in document.error_detail

    # The error edge routed before any enrichment node ran.
    assert any(e["node"] == "embed" and e["error_type"] == "permanent" for e in result.errors)


# ---------------------------------------------------------------------------
# Idempotency — re-running on a processed doc is a no-op (status preserved).
# ---------------------------------------------------------------------------


async def test_reingest_processed_doc_is_noop(db_session: AsyncSession) -> None:
    """Re-running on the same content_hash after success is a no-op."""
    source_id = await _make_source(db_session)
    provider = FakeLLMProvider()
    doc = _three_docs()[0]

    first = await run_ingestion(provider, db_session, doc, source_id=source_id)
    assert first.status == "processed"
    assert first.document_id is not None
    first_chunks = first.chunk_count

    # Confirm the document_hash row is processed.
    content_hash = compute_content_hash(doc.body_markdown)
    row = (
        await db_session.execute(select(Document).where(Document.content_hash == content_hash))
    ).scalar_one()
    assert row.status == "processed"

    # Re-run: should short-circuit (skipped), reusing the same row, no duplicates.
    second = await run_ingestion(provider, db_session, doc, source_id=source_id)
    assert second.status == "skipped"
    assert second.document_id == first.document_id
    assert second.chunk_count == first_chunks  # not doubled

    # Exactly one documents row for this hash.
    n_docs = await db_session.execute(
        select(func.count()).select_from(Document).where(Document.content_hash == content_hash)
    )
    assert int(n_docs.scalar_one()) == 1


# ---------------------------------------------------------------------------
# max_tokens wiring (CRITICAL 2) — every extraction call must pass a budget.
# ---------------------------------------------------------------------------


async def test_max_tokens_wired_on_all_extraction_calls(db_session: AsyncSession) -> None:
    """All 4 structured extraction calls pass a non-None max_tokens (CRITICAL 2).

    On the REAL run gpt-5-mini is a reasoning model; with no budget the provider
    maps ``max_tokens=None`` to ``max_completion_tokens=None`` and the structured
    output can truncate -> ``StructuredOutputError`` -> the enrichment slice is
    silently dropped. This asserts the graph now hands each extraction call an
    explicit budget, captured by the fake per (agent, node).
    """
    source_id = await _make_source(db_session)
    provider = FakeLLMProvider()
    doc = _three_docs()[0]

    result = await run_ingestion(provider, db_session, doc, source_id=source_id)
    assert result.status == "processed"

    extraction_nodes = [
        "extract_metadata",
        "extract_entities",
        "classify_topics",
        "extract_events",
    ]
    for node in extraction_nodes:
        key = ("ingestion_pipeline", node)
        assert key in provider.max_tokens_seen, f"{node} never called complete_structured"
        seen = provider.max_tokens_seen[key]
        assert seen is not None, f"{node} passed max_tokens=None (truncation risk on gpt-5)"
        assert seen == EXTRACTION_MAX_TOKENS
    # And the sized ceiling is generous enough for the largest capped JSON.
    assert EXTRACTION_MAX_TOKENS >= 4000


# ---------------------------------------------------------------------------
# Real-commit durability (CRITICAL 1, task 3) + concurrency (task 4).
#
# The ``db_session`` fixture binds the per-test session to a SAVEPOINT on a
# rolled-back outer transaction, so a ``commit()`` inside it only releases the
# savepoint — it never reaches the real DB. To PROVE ``run_ingestion``'s commit is
# durable (and to exercise the cross-connection race the savepoint fix targets),
# these tests build an INDEPENDENT, non-savepoint sessionmaker straight off the
# conftest session-scoped ``engine`` (against ``pathword_test``). Each writes real
# committed rows and deletes them (by document_id, which CASCADEs to the artifact
# tables) in a ``finally`` so the tests are repeatable.
# ---------------------------------------------------------------------------


def _committing_sessionmaker(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """An independent sessionmaker whose ``commit()`` hits the real test DB.

    Unlike the ``db_session`` fixture this is NOT bound to a savepoint connection,
    so commits are durable and visible cross-connection — exactly what a
    durability/concurrency proof needs.
    """
    return async_sessionmaker(engine, expire_on_commit=False, autoflush=False)


async def _commit_source(maker: async_sessionmaker[AsyncSession]) -> uuid.UUID:
    """Create + COMMIT a Source on its own connection; return its id."""
    async with maker() as s:
        source = Source(name=f"DurabilitySrc {uuid.uuid4()}", source_type="mock", source_key="mock")
        s.add(source)
        await s.flush()
        sid = source.id
        await s.commit()
    return sid


async def _cleanup(maker: async_sessionmaker[AsyncSession], source_id: uuid.UUID) -> None:
    """Delete every documents row for ``source_id`` (CASCADE) then the source."""
    async with maker() as s:
        await s.execute(delete(Document).where(Document.source_id == source_id))
        await s.execute(delete(Source).where(Source.id == source_id))
        await s.commit()


@pytest.fixture(name="committing_maker")
async def _committing_maker_fixture(
    engine: AsyncEngine,
) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    """Independent committing sessionmaker bound to the test engine."""
    yield _committing_sessionmaker(engine)


async def test_committed_terminal_status_visible_cross_connection(
    committing_maker: async_sessionmaker[AsyncSession],
) -> None:
    """run_ingestion's commit is REAL: a 'failed' and a 'processed' terminal status
    are both visible from a SEPARATE connection (proves it is not savepoint-local).
    """
    source_id = await _commit_source(committing_maker)
    failed_doc = _raw_doc(
        external_id="dur-fail-0001",
        title="Durability Failed Doc",
        body=_BODY_MARQETA,
    )
    ok_doc = _raw_doc(
        external_id="dur-ok-0001",
        title="Durability Processed Doc",
        body=_BODY_STRIPE,
    )
    try:
        # (a) Structural failure -> status='failed', committed.
        async with committing_maker() as run_session:
            failing = FakeLLMProvider(fail_on={("ingestion_pipeline", "embed")})
            failed_result = await run_ingestion(
                failing, run_session, failed_doc, source_id=source_id
            )
        assert failed_result.status == "failed"
        assert failed_result.document_id is not None

        # (b) Happy path -> status='processed', committed.
        async with committing_maker() as run_session:
            ok_result = await run_ingestion(
                FakeLLMProvider(), run_session, ok_doc, source_id=source_id
            )
        assert ok_result.status == "processed"
        assert ok_result.document_id is not None

        # Open a FRESH connection/session and read both back — if the commits were
        # savepoint-local these rows would not exist here.
        async with committing_maker() as verify_session:
            failed_row = await verify_session.get(Document, failed_result.document_id)
            ok_row = await verify_session.get(Document, ok_result.document_id)
            assert failed_row is not None
            assert failed_row.status == "failed"
            assert failed_row.error_detail is not None and "embed" in failed_row.error_detail
            assert ok_row is not None
            assert ok_row.status == "processed"
            # The processed doc really persisted artifacts cross-connection.
            n_chunks = await verify_session.execute(
                select(func.count())
                .select_from(DocumentChunk)
                .where(DocumentChunk.document_id == ok_result.document_id)
            )
            assert int(n_chunks.scalar_one()) > 0
    finally:
        await _cleanup(committing_maker, source_id)


async def test_concurrent_duplicate_content_hash_skips_no_duplicate(
    committing_maker: async_sessionmaker[AsyncSession],
) -> None:
    """The P2.7 race: a Document for content_hash X is already committed (another
    worker owns it). Running the pipeline on the SAME hash must NOT raise, must
    return skipped (owned-elsewhere), and must leave exactly ONE documents row.
    """
    source_id = await _commit_source(committing_maker)
    doc = _raw_doc(external_id="race-0001", title="Race Doc", body=_BODY_CROSSRIVER)
    content_hash = compute_content_hash(doc.body_markdown)
    try:
        # Worker A: commit a 'processing' row for this hash on its own connection.
        async with committing_maker() as a_session:
            owned = Document(
                source_id=source_id,
                doc_type=doc.doc_type,
                title=doc.title,
                url=str(doc.url),
                published_at=doc.published_at,
                raw_text=doc.body_markdown,
                content_hash=content_hash,
                language="en",
                status="processing",
                is_synthetic=True,
            )
            a_session.add(owned)
            await a_session.flush()
            owned_id = owned.id
            await a_session.commit()

        # Worker B: run the full pipeline on the same hash. Its fetch SELECT sees
        # the committed row -> skip (owned-elsewhere), no double-process, no raise.
        async with committing_maker() as b_session:
            result = await run_ingestion(FakeLLMProvider(), b_session, doc, source_id=source_id)
        assert result.status == "skipped"
        assert result.document_id == owned_id

        # Exactly one documents row for the hash (no duplicate inserted).
        async with committing_maker() as verify_session:
            n_docs = await verify_session.execute(
                select(func.count())
                .select_from(Document)
                .where(Document.content_hash == content_hash)
            )
            assert int(n_docs.scalar_one()) == 1
            # The owner's row was NOT advanced/clobbered by worker B.
            row = await verify_session.get(Document, owned_id)
            assert row is not None
            assert row.status == "processing"
            # B did not persist artifacts for the owned row.
            n_chunks = await verify_session.execute(
                select(func.count())
                .select_from(DocumentChunk)
                .where(DocumentChunk.document_id == owned_id)
            )
            assert int(n_chunks.scalar_one()) == 0
    finally:
        await _cleanup(committing_maker, source_id)


async def test_fetch_savepoint_recovers_from_integrity_error(
    committing_maker: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Directly exercise the SAVEPOINT recovery path (CRITICAL 1 mechanism).

    Forces the true race window: a committed 'processed' row for hash X already
    exists, but fetch's initial SELECT is patched to miss it, so the INSERT runs
    and trips ``uq_documents_content_hash`` -> ``IntegrityError``. The
    ``begin_nested`` savepoint must absorb that (outer txn intact), re-SELECT the
    winner, and return skipped — never poisoning the transaction, never raising.
    """
    source_id = await _commit_source(committing_maker)
    doc = _raw_doc(external_id="sp-race-0001", title="Savepoint Race", body=_BODY_STRIPE)
    content_hash = compute_content_hash(doc.body_markdown)
    try:
        # Pre-commit a PROCESSED winner row on an independent connection.
        async with committing_maker() as a_session:
            winner = Document(
                source_id=source_id,
                doc_type=doc.doc_type,
                title=doc.title,
                url=str(doc.url),
                published_at=doc.published_at,
                raw_text=doc.body_markdown,
                content_hash=content_hash,
                language="en",
                status="processed",
                is_synthetic=True,
            )
            a_session.add(winner)
            await a_session.flush()
            winner_id = winner.id
            await a_session.commit()

        # Patch the module's ``select`` so ONLY fetch's first content_hash lookup
        # returns no row (forcing the insert path); every other select is real.
        calls = {"n": 0}
        real_pipeline_select = pipeline_mod.select

        def _blinding_select(*args: object, **kwargs: object) -> object:
            # The first call in the run is fetch's content_hash SELECT — blind it
            # by pointing the query at an impossible hash so it returns None.
            if calls["n"] == 0 and args and args[0] is Document:
                calls["n"] += 1
                return select(Document).where(Document.content_hash == "0" * 64)
            return real_pipeline_select(*args, **kwargs)

        monkeypatch.setattr(pipeline_mod, "select", _blinding_select)

        async with committing_maker() as b_session:
            result = await run_ingestion(FakeLLMProvider(), b_session, doc, source_id=source_id)
            # No raise, recovered to skipped, and the SAME outer session is still
            # usable afterwards (proves the txn was not poisoned by the savepoint).
            assert result.status == "skipped"
            assert result.document_id == winner_id
            still_usable = await b_session.execute(select(func.count()).select_from(Document))
            assert int(still_usable.scalar_one()) >= 1

        # Exactly one row for the hash — the savepoint rolled back the losing insert.
        async with committing_maker() as verify_session:
            n_docs = await verify_session.execute(
                select(func.count())
                .select_from(Document)
                .where(Document.content_hash == content_hash)
            )
            assert int(n_docs.scalar_one()) == 1
    finally:
        await _cleanup(committing_maker, source_id)
