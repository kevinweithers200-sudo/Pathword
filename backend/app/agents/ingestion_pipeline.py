"""``ingestion_pipeline`` — the per-document LangGraph that derives every artifact.

Converts one :class:`~app.ingestion.connectors.base.RawDocument` into the full set
of derived rows — normalized text, chunks + embeddings, metadata + summary,
entities, topic assignments, and events — in a single Postgres transaction
(Section 4.1). Runs once per document; in production it is driven by the ARQ
``ingest_document`` job (P2.7) which injects the OpenAI provider + the app
session, and in tests by :class:`~tests.fakes.fake_provider.FakeLLMProvider` + the
``pathword_test`` session — the graph is identical either way because it is built
against the :class:`~app.llm.provider.LLMProvider` abstraction.

The nine spine nodes (Section 4.1, with ``summarize`` folded into
``extract_metadata`` — see the module note below)::

    START -> fetch -> extract_text -> chunk -> embed
          -> extract_metadata -> extract_entities -> classify_topics
          -> extract_events -> persist -> END

    structural failure (fetch | extract_text | chunk | embed) -> mark_failed -> END
    enrichment failure (extract_metadata | ... | extract_events) -> logged, skipped,
        graph CONTINUES (partial success — persist still runs).

Failure semantics (Section 4.1 "Failure handling")
--------------------------------------------------
- **Structural** nodes (``fetch`` through ``embed``) are load-bearing: a terminal
  failure records a permanent :class:`~app.agents.types.NodeError`, routes to
  ``mark_failed`` which sets ``documents.status='failed'`` (and the error on
  ``documents.error_detail`` + the ``ingestion_runs`` row), and ends.
- **Enrichment** nodes (``extract_metadata`` through ``extract_events``) are
  partial-success: a terminal failure is logged, appended to ``state["errors"]``,
  the node yields its empty/default slice, and the graph continues to ``persist``
  — so a doc with flaky entity extraction still gets chunks + embeddings +
  ``status='processed'`` with the error noted.

Idempotency (Section 4.1, §6.2.3) is keyed on ``documents.content_hash``: ``fetch``
short-circuits with a no-op when a ``status='processed'`` row with the same hash
already exists (status preserved). Within a fresh persist, every per-table write
is delete-existing-then-insert by the document's natural key, so re-processing a
``failed``/``pending`` document replaces its artifacts rather than duplicating
them.

This module imports the provider **ABC** only — never ``openai`` — and no
model-name literal (roles resolve to models inside the provider via the
registry), keeping the §3.7 model-literal lint confined to ``app/llm/models.py``.
The graph is compiled **without a checkpointer** (it runs to completion per
document; the Postgres checkpointer is the chat agent's, P3).
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import TYPE_CHECKING, Any, TypedDict, cast

from langgraph.graph import END, START, StateGraph
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError

from app.agents.graph_utils import coerce_trace_id_to_uuid, node_handler
from app.agents.prompts import ingestion as prompts
from app.agents.types import NodeError, make_node_error
from app.core.logging import get_logger
from app.ingestion.connectors.base import RawDocument
from app.llm.models import ModelRole
from app.llm.provider import LLMCallContext
from app.models.competitor import Competitor
from app.models.document import Document
from app.models.event import Event
from app.models.extracted_entity import ExtractedEntity
from app.models.topic import DocumentTopic, Topic
from app.rag.chunking import Chunk, chunk_markdown
from app.rag.embeddings import embed_chunks, persist_chunks
from app.schemas.extraction import (
    EXTRACTION_SCHEMA_VERSION,
    TOPIC_CONFIDENCE_THRESHOLD,
    EntityExtractionResult,
    EventExtractionResult,
    MetadataExtraction,
    TopicClassificationResult,
)

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph
    from sqlalchemy.ext.asyncio import AsyncSession

    from app.llm.provider import LLMProvider

logger = get_logger(__name__)

AGENT_NAME = "ingestion_pipeline"

# Token budget for the four structured extraction calls (CRITICAL 2). The
# EXTRACTION/CLASSIFICATION roles resolve (in the registry) to a reasoning model;
# the provider maps this onto ``max_completion_tokens``, which a reasoning model
# spends on BOTH hidden reasoning AND the visible JSON. With NO budget the model
# can truncate the structured output mid-JSON -> ``LengthFinishReasonError`` ->
# the provider raises ``StructuredOutputError`` (terminal, not retried) -> the
# enrichment node is swallowed by partial-success and the doc silently loses that
# slice on the REAL OpenAI run. The largest capped JSON here is extract_entities
# (entities cap 50, each ~6 short fields); events cap 10 and topics cap 10 are far
# smaller. 6000 leaves generous reasoning headroom on top of that worst-case JSON.
#
# This is a CEILING, not a target: you are billed only for completion tokens
# actually produced, so an oversized ceiling costs nothing on a small document —
# it only prevents a truncation failure. Sized once here so all four calls agree.
EXTRACTION_MAX_TOKENS = 6000


# ---------------------------------------------------------------------------
# State schema (Section 4.1). Field names follow §4.1; the per-slice value types
# are the typed extraction models / chunking value objects this codebase already
# defines (rather than re-declaring loose dicts), so the state is exactly what the
# nodes pass.
# ---------------------------------------------------------------------------


class IngestionState(TypedDict, total=False):
    """The typed graph state threaded through every ingestion node (Section 4.1)."""

    # Inputs / identity.
    raw_document: RawDocument
    source_id: str
    trace_id: str
    document_id: str  # documents.id (set by fetch; status=pending/processing on entry)

    # Structural artifacts.
    raw_text: str | None  # as fetched (body_markdown for mock data)
    extracted_text: str | None  # normalized plain text + heading map (OCR seam)
    chunks: list[Chunk]  # {chunk_index, text, token_count, section_path}
    embeddings: list[list[float]]  # parallel to chunks, 1536 dims each

    # Enrichment artifacts (partial-success).
    metadata: MetadataExtraction | None
    entities: EntityExtractionResult | None
    topic_labels: TopicClassificationResult | None
    events: EventExtractionResult | None
    summary: str | None

    # Control.
    errors: list[NodeError]
    status: str  # 'processing' | 'processed' | 'failed' | 'skipped'
    skipped: bool  # True when fetch short-circuited an already-processed duplicate


# ---------------------------------------------------------------------------
# Result object returned by run_ingestion (the worker + the test consume this).
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class IngestionResult:
    """Outcome of one ``run_ingestion`` call.

    ``status`` is the terminal ``documents.status`` (``'processed'`` |
    ``'failed'`` | ``'skipped'`` when an already-processed duplicate was a
    no-op). ``errors`` carries every :class:`~app.agents.types.NodeError`
    recorded during the run (enrichment partial-failures included).
    """

    document_id: uuid.UUID | None
    status: str
    chunk_count: int
    entity_count: int
    topic_count: int
    event_count: int
    errors: list[NodeError]


# ---------------------------------------------------------------------------
# Small helpers.
# ---------------------------------------------------------------------------


def compute_content_hash(raw_text: str) -> str:
    """sha256 hex of the raw document text — the ``documents.content_hash`` key.

    Mirrors the P2.5 / P1.5 convention (``hashlib.sha256(raw.encode('utf-8'))``)
    so this graph dedupes on exactly the value the worker/connector would store.
    """
    return hashlib.sha256(raw_text.encode("utf-8")).hexdigest()


def _ctx(state: IngestionState, node: str) -> LLMCallContext:
    """Build the per-call attribution the provider records to ``llm_calls``."""
    return LLMCallContext(trace_id=str(state["trace_id"]), agent=AGENT_NAME, node=node)


def _parse_event_date(value: str | None) -> date | None:
    """Parse an ISO-8601 date string to a ``date``; ``None``/unparseable -> None.

    Events carry ``event_date`` only when present in the text (never inferred);
    a malformed value is dropped rather than failing the whole persist.
    """
    if not value:
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None


def _has_permanent_error(state: IngestionState) -> bool:
    """True if any recorded NodeError is permanent (drives the structural edge)."""
    return any(e["error_type"] == "permanent" for e in state.get("errors", []))


# ---------------------------------------------------------------------------
# The graph factory.
# ---------------------------------------------------------------------------


def build_ingestion_graph(
    provider: LLMProvider,
    session: AsyncSession,
    *,
    ingestion_run_id: uuid.UUID | None = None,
    existing_document_id: uuid.UUID | None = None,
) -> CompiledStateGraph[IngestionState, Any, IngestionState, IngestionState]:
    """Build & compile the per-document ingestion graph (Section 4.1).

    Parameters
    ----------
    provider:
        The :class:`~app.llm.provider.LLMProvider` the LLM nodes call
        (``FakeLLMProvider`` in tests, the OpenAI provider in the worker).
    session:
        The ``AsyncSession`` whose transaction ``persist`` / ``mark_failed`` write
        into. The caller owns the transaction boundary (``commit`` after a
        successful run); the graph only ``flush``es so one document is a single
        unit of work the caller commits atomically.
    ingestion_run_id:
        Optional ``ingestion_runs.id`` to record the error onto when a structural
        failure marks the document failed (the worker supplies the run row; the
        unit test may omit it).
    existing_document_id:
        Optional ``documents.id`` of a row that ALREADY exists (a ``pending`` row
        the ARQ ``run_source_ingestion`` fan-out inserted, P2.7). When set, the
        ``fetch`` node loads and **claims** that specific row by id — flipping a
        ``pending``/``failed`` row to ``processing`` — instead of deduping a fresh
        ``RawDocument`` on ``content_hash`` and inserting. This is the worker's
        ``ingest_document`` path: the job was enqueued for exactly this row, so it
        is the rightful owner and claiming a ``pending`` row is correct (the
        content-hash insert dedup is irrelevant — the row is already persisted).
        A redelivered job that finds the row already ``processed`` skips it
        (idempotent no-op), and a row mid-flight in ``processing`` is re-claimed
        and re-processed (persist is delete-then-insert by ``document_id``, so
        re-processing replaces rather than duplicates). When ``None`` the legacy
        connector-driven path (dedup + insert) runs unchanged.

    The graph is compiled **without a checkpointer** (runs to completion per doc).
    Both ``provider`` and ``session`` are captured by the node closures, so the
    state stays JSON-light and the graph is rebuilt per document (deterministic,
    no cross-document leakage).
    """

    # -- structural nodes ---------------------------------------------------
    #
    # A structural node's *body* is wrapped by ``node_handler`` (retry-with-backoff
    # on transient provider errors + timing/logging). Whatever escapes the handler
    # (a terminal error, or a transient error that exhausted its retries) is caught
    # by ``_structural_node`` and recorded as a **permanent** NodeError in state, so
    # the conditional router can route the document to ``mark_failed`` instead of
    # crashing ``ainvoke`` (Section 4.1: structural failure -> status='failed').

    def _structural_node(node: str, impl: Any) -> Any:
        wrapped = node_handler(AGENT_NAME, node)(impl)

        async def outer(state: IngestionState) -> dict[str, Any]:
            try:
                return await wrapped(state)  # type: ignore[no-any-return]
            except Exception as exc:  # noqa: BLE001 — convert to a routable NodeError
                error = make_node_error(node=node, message=str(exc), error_type="permanent")
                existing = list(state.get("errors", []))
                existing.append(error)
                return {"errors": existing, "status": "failed"}

        return outer

    def _resolve_existing(existing: Document, raw_text: str, content_hash: str) -> dict[str, Any]:
        """Decide the fetch outcome for a row that already owns ``content_hash``.

        Three cases (§6.2.3 idempotency + the P2.7 concurrency contract):
        - ``processed`` -> idempotent no-op, skip with the status preserved.
        - ``pending``/``processing`` -> ANOTHER worker (or this same job, racing
          a retry) already owns this document. Do NOT double-process: skip
          gracefully (no NodeError) and let the owner finish. ``processing`` in
          particular means a concurrent run is mid-flight — re-driving it here
          would race that worker's writes.
        - ``failed`` -> a prior attempt left it failed; reuse the row and
          re-process (flip to ``processing``).
        """
        if existing.status == "processed":
            logger.info(
                "ingestion.skip_processed_duplicate",
                document_id=str(existing.id),
                content_hash=content_hash,
            )
            return {
                "document_id": str(existing.id),
                "raw_text": raw_text,
                "status": "skipped",
                "skipped": True,
            }
        if existing.status in ("pending", "processing"):
            # Owned elsewhere (concurrent ingestion of the same hash, P2.7). Skip
            # without raising — this is a clean race, not a failure.
            logger.info(
                "ingestion.skip_owned_elsewhere",
                document_id=str(existing.id),
                content_hash=content_hash,
                existing_status=existing.status,
            )
            return {
                "document_id": str(existing.id),
                "raw_text": raw_text,
                "status": "skipped",
                "skipped": True,
            }
        # 'failed' (or any other non-terminal-success state): reuse + re-process.
        existing.status = "processing"
        return {
            "document_id": str(existing.id),
            "raw_text": raw_text,
            "status": "processing",
            "skipped": False,
        }

    async def _claim_owned_document(state: IngestionState) -> dict[str, Any]:
        """Claim the pre-existing ``existing_document_id`` row (worker path, P2.7).

        The ARQ ``ingest_document`` job was enqueued for exactly this row, so this
        job is its rightful owner — unlike the dedup path, a ``pending`` row here
        is ours to claim, not a concurrent worker's. Loads the row by id and:
        - ``processed`` -> idempotent no-op (a redelivered job; status preserved).
        - ``pending``/``failed``/``processing`` -> flip to ``processing`` and
          carry its persisted ``raw_text`` forward as the document body.

        The row's ``raw_text`` is the same ``body_markdown`` the connector stored,
        so the downstream nodes (extract_text/chunk/embed/...) are byte-identical
        to the connector-driven path — only the entry differs.
        """
        assert existing_document_id is not None  # noqa: S101 — guarded by caller
        document = await session.get(Document, existing_document_id)
        if document is None:  # pragma: no cover — the fan-out just inserted it
            raise RuntimeError(f"ingest_document: documents row {existing_document_id} not found")
        if document.status == "processed":
            logger.info(
                "ingestion.skip_processed_duplicate",
                document_id=str(document.id),
                content_hash=document.content_hash,
            )
            return {
                "document_id": str(document.id),
                "raw_text": document.raw_text,
                "status": "skipped",
                "skipped": True,
            }
        document.status = "processing"
        await session.flush()
        return {
            "document_id": str(document.id),
            "raw_text": document.raw_text,
            "status": "processing",
            "skipped": False,
        }

    async def _fetch_impl(state: IngestionState) -> dict[str, Any]:
        """Load/validate the input doc, dedupe on content_hash, create the row.

        Two entry modes (P2.7):
        - **Worker / ingest_document** (``existing_document_id`` set): the
          fan-out already inserted a ``pending`` row, so this node CLAIMS that row
          by id (see ``_claim_owned_document``) — no content-hash dedup, no insert.
        - **Connector-driven** (``existing_document_id`` is ``None``): for the mock
          corpus the RawDocument is handed to the graph as input
          (``connector.fetch`` runs in the worker, P2.7); this node validates it
          into state, computes ``content_hash``, and either (a) short-circuits with
          a no-op when a ``status='processed'`` duplicate already exists (status
          preserved, §6.2.3), (b) skips gracefully when a ``pending``/``processing``
          row is owned by a concurrent worker, or (c) creates/reuses a row and flips
          it to ``processing``.

        Concurrency safety (CRITICAL 1, P2.7): P2.7 enqueues one job per document
        and a retry can race the original on the SAME ``content_hash``. The SELECT
        below can miss a row that a racing worker has not yet committed, so the
        insert can still violate ``uq_documents_content_hash``. That insert is
        therefore wrapped in a SAVEPOINT (``begin_nested``): on the resulting
        ``IntegrityError`` only the savepoint is rolled back — the outer asyncpg
        transaction stays usable — and we re-SELECT the now-visible winning row
        and treat it exactly like the "already exists" branch (skip if
        processed/owned, reuse if failed). This makes the unique constraint a real
        guard instead of a transaction-poisoning trap that would crash
        ``mark_failed`` downstream.
        """
        # Worker path: claim the pre-inserted pending row by id (no dedup/insert).
        if existing_document_id is not None:
            return await _claim_owned_document(state)

        raw_document = state["raw_document"]
        raw_text = raw_document.body_markdown
        content_hash = compute_content_hash(raw_text)

        existing = (
            await session.execute(select(Document).where(Document.content_hash == content_hash))
        ).scalar_one_or_none()
        if existing is not None:
            return _resolve_existing(existing, raw_text, content_hash)

        # No row seen — try to insert. A concurrent worker may have inserted the
        # same hash since our SELECT; the SAVEPOINT keeps that IntegrityError from
        # poisoning the outer transaction so we can recover by re-SELECTing.
        document = Document(
            source_id=uuid.UUID(state["source_id"]),
            doc_type=raw_document.doc_type,
            title=raw_document.title,
            url=str(raw_document.url),
            published_at=raw_document.published_at,
            raw_text=raw_text,
            content_hash=content_hash,
            language="en",
            status="processing",
            is_synthetic=raw_document.is_synthetic,
        )
        try:
            async with session.begin_nested():
                session.add(document)
                await session.flush()
        except IntegrityError:
            # The other worker won the race. The savepoint rolled back (outer txn
            # intact); the winning row is now visible — resolve against it.
            logger.info(
                "ingestion.insert_race_lost",
                content_hash=content_hash,
            )
            winner = (
                await session.execute(select(Document).where(Document.content_hash == content_hash))
            ).scalar_one_or_none()
            if winner is None:  # pragma: no cover — the constraint guarantees one exists
                raise RuntimeError(
                    f"content_hash {content_hash} hit IntegrityError but no row is visible"
                ) from None
            return _resolve_existing(winner, raw_text, content_hash)

        return {
            "document_id": str(document.id),
            "raw_text": raw_text,
            "status": "processing",
            "skipped": False,
        }

    async def _extract_text_impl(state: IngestionState) -> dict[str, Any]:
        """Normalize ``raw_text`` into the text the chunker/extractors consume.

        This is the designed **OCR seam** (Section 3.8): it dispatches on content
        type and a future ``application/pdf`` branch slots an OCR step in here
        without touching any other node. For the mock corpus the body is already
        markdown, so this is a near-passthrough (strip a trailing-whitespace tail).
        """
        if state.get("skipped"):
            return {}
        raw_text = state.get("raw_text") or ""
        # Mock corpus: markdown body is the plain text + heading map the chunker
        # already understands (it parses ATX headings into section_path). OCR /
        # html->md conversion for binary doc types lands here in a later phase.
        extracted = raw_text.strip()
        return {"extracted_text": extracted}

    async def _chunk_impl(state: IngestionState) -> dict[str, Any]:
        """Token-aware, heading-carrying, per-doc_type splitting (Section 6.1).

        Passes ``doc_type`` so the chunker applies the §6.1.3 atomic-unit rule:
        ``earnings_call`` splits by speaker turn, ``regulatory_announcement`` by
        numbered clause, the rest by paragraph group.
        """
        if state.get("skipped"):
            return {}
        text = state.get("extracted_text") or ""
        raw_document = state["raw_document"]
        chunks = chunk_markdown(text, title=raw_document.title, doc_type=raw_document.doc_type)
        return {"chunks": chunks}

    async def _embed_impl(state: IngestionState) -> dict[str, Any]:
        """Embed the chunks via the injected provider (Section 6.2, batched ≤100)."""
        if state.get("skipped"):
            return {}
        chunks = state.get("chunks") or []
        title = state["raw_document"].title
        embeddings = await embed_chunks(provider, chunks, title=title, ctx=_ctx(state, "embed"))
        return {"embeddings": embeddings}

    fetch = _structural_node("fetch", _fetch_impl)
    extract_text = _structural_node("extract_text", _extract_text_impl)
    chunk = _structural_node("chunk", _chunk_impl)
    embed = _structural_node("embed", _embed_impl)

    # -- enrichment nodes (partial-success) ---------------------------------
    #
    # Same wrap as structural, but the catch routes to ``_enrichment_failure``
    # (records a NodeError, returns the node's empty slice, graph CONTINUES to
    # persist — Section 4.1 partial-success). Transient provider errors are still
    # retried by ``node_handler`` *inside* the impl; only a terminal error (or one
    # that exhausts retries) reaches the catch.

    def _enrichment_node(node: str, impl: Any) -> Any:
        wrapped = node_handler(AGENT_NAME, node)(impl)

        async def outer(state: IngestionState) -> dict[str, Any]:
            if state.get("skipped"):
                return {}
            try:
                return await wrapped(state)  # type: ignore[no-any-return]
            except Exception as exc:  # noqa: BLE001 — partial-success: log + continue
                return _enrichment_failure(state, node, exc)

        return outer

    async def _extract_metadata_impl(state: IngestionState) -> dict[str, Any]:
        """Structured ``MetadataExtraction`` (EXTRACTION role). Summary folded in here."""
        text = state.get("extracted_text") or ""
        title = state["raw_document"].title
        result = await provider.complete_structured(
            role=ModelRole.EXTRACTION,
            system=prompts.EXTRACT_METADATA_SYSTEM,
            prompt=prompts.build_user_prompt(title=title, text=text),
            schema=MetadataExtraction,
            ctx=_ctx(state, "extract_metadata"),
            max_tokens=EXTRACTION_MAX_TOKENS,
        )
        return {"metadata": result, "summary": result.summary}

    async def _extract_entities_impl(state: IngestionState) -> dict[str, Any]:
        """Structured ``EntityExtractionResult`` (EXTRACTION role)."""
        text = state.get("extracted_text") or ""
        title = state["raw_document"].title
        result = await provider.complete_structured(
            role=ModelRole.EXTRACTION,
            system=prompts.EXTRACT_ENTITIES_SYSTEM,
            prompt=prompts.build_user_prompt(title=title, text=text),
            schema=EntityExtractionResult,
            ctx=_ctx(state, "extract_entities"),
            max_tokens=EXTRACTION_MAX_TOKENS,
        )
        return {"entities": result}

    async def _classify_topics_impl(state: IngestionState) -> dict[str, Any]:
        """Structured ``TopicClassificationResult`` (CLASSIFICATION role)."""
        text = state.get("extracted_text") or ""
        title = state["raw_document"].title
        result = await provider.complete_structured(
            role=ModelRole.CLASSIFICATION,
            system=prompts.CLASSIFY_TOPICS_SYSTEM,
            prompt=prompts.build_user_prompt(title=title, text=text),
            schema=TopicClassificationResult,
            ctx=_ctx(state, "classify_topics"),
            max_tokens=EXTRACTION_MAX_TOKENS,
        )
        return {"topic_labels": result}

    async def _extract_events_impl(state: IngestionState) -> dict[str, Any]:
        """Structured ``EventExtractionResult`` (EXTRACTION role)."""
        text = state.get("extracted_text") or ""
        title = state["raw_document"].title
        result = await provider.complete_structured(
            role=ModelRole.EXTRACTION,
            system=prompts.EXTRACT_EVENTS_SYSTEM,
            prompt=prompts.build_user_prompt(title=title, text=text),
            schema=EventExtractionResult,
            ctx=_ctx(state, "extract_events"),
            max_tokens=EXTRACTION_MAX_TOKENS,
        )
        return {"events": result}

    extract_metadata = _enrichment_node("extract_metadata", _extract_metadata_impl)
    extract_entities = _enrichment_node("extract_entities", _extract_entities_impl)
    classify_topics = _enrichment_node("classify_topics", _classify_topics_impl)
    extract_events = _enrichment_node("extract_events", _extract_events_impl)

    # -- terminal nodes -----------------------------------------------------

    @node_handler(AGENT_NAME, "persist")
    async def persist(state: IngestionState) -> dict[str, Any]:
        """Single transaction: write all artifacts; set ``status='processed'``.

        Idempotent per natural key: ``persist_chunks`` replaces the chunk set on
        ``(document_id, chunk_index)``, and entities/topics/events are
        delete-existing-then-insert for ``document_id`` — so a re-process replaces
        rather than duplicates. The caller commits; this node only flushes.
        """
        if state.get("skipped"):
            # No-op duplicate: nothing to write, status already 'processed'.
            return {"status": "skipped"}

        document_id = uuid.UUID(state["document_id"])
        document = await session.get(Document, document_id)
        if document is None:  # pragma: no cover — fetch always creates it
            raise RuntimeError(f"document {document_id} vanished before persist")

        # Resolve competitor names -> ids once (metadata + events may name them).
        competitor_lookup = await _build_competitor_lookup(session)

        # 1. Chunks + embeddings (idempotent on (document_id, chunk_index)).
        chunks = state.get("chunks") or []
        embeddings = state.get("embeddings") or []
        chunk_count = await persist_chunks(session, document_id, chunks, embeddings)

        # 2. Entities (delete-existing-then-insert).
        entity_count = await _persist_entities(
            session, document_id, state.get("entities"), competitor_lookup
        )

        # 3. Topics (drop sub-threshold; map name -> seeded topic_id).
        topic_count = await _persist_topics(session, document_id, state.get("topic_labels"))

        # 4. Events (delete-existing-then-insert; stamp payload schema_version).
        event_count = await _persist_events(
            session, document_id, state.get("events"), competitor_lookup
        )

        # 5. Document-level fields: summary, language, competitor_id, metadata, status.
        metadata = state.get("metadata")
        if metadata is not None:
            document.summary = metadata.summary
            document.language = metadata.language
            if metadata.normalized_title:
                document.metadata_ = {
                    **(document.metadata_ or {}),
                    "normalized_title": metadata.normalized_title,
                }
            comp_id = _match_competitor(metadata.competitor_name, competitor_lookup)
            if comp_id is not None:
                document.competitor_id = comp_id
        document.status = "processed"
        document.error_detail = None
        await session.flush()

        logger.info(
            "ingestion.persisted",
            document_id=str(document_id),
            chunks=chunk_count,
            entities=entity_count,
            topics=topic_count,
            events=event_count,
        )
        return {"status": "processed"}

    @node_handler(AGENT_NAME, "mark_failed")
    async def mark_failed(state: IngestionState) -> dict[str, Any]:
        """Structural failure terminal: set ``status='failed'`` + record the error.

        Writes the joined ``NodeError`` messages to ``documents.error_detail`` and,
        when an ``ingestion_runs`` row was supplied, to its ``error_detail`` too
        (Section 4.1: "records the NodeError list in ingestion_runs.detail").

        Durability (CRITICAL 1): the failed marker MUST land so the worker does not
        re-pick a doc that is permanently broken. The only structural DB error that
        could poison the outer transaction — a duplicate ``content_hash`` insert in
        ``fetch`` — is now absorbed by a SAVEPOINT there and never reaches here, so
        this update runs on a clean session in every normal path. Defensively, if
        the session is nonetheless in a needs-rollback state (a DB error escaped a
        node without poisoning being recovered), the ``get``/``flush`` would raise
        ``PendingRollbackError``; we let that propagate loudly with an explicit log
        rather than silently swallowing it — a marker that cannot be written is an
        operational signal, never a no-op, and ``run_ingestion`` surfaces it.
        """
        errors = state.get("errors", [])
        detail = "; ".join(f"{e['node']}: {e['message']}" for e in errors) or "structural failure"

        document_id_str = state.get("document_id")
        try:
            if document_id_str is not None:
                document = await session.get(Document, uuid.UUID(document_id_str))
                if document is not None:
                    document.status = "failed"
                    document.error_detail = detail[:2000]

            if ingestion_run_id is not None:
                from app.models.ingestion_run import IngestionRun

                run = await session.get(IngestionRun, ingestion_run_id)
                if run is not None:
                    run.error_detail = detail[:2000]
            await session.flush()
        except Exception:  # noqa: BLE001 — log loudly, never silently drop the marker
            logger.error(
                "ingestion.mark_failed_write_failed",
                document_id=document_id_str,
                detail=detail,
            )
            raise

        logger.warning("ingestion.mark_failed", document_id=document_id_str, detail=detail)
        return {"status": "failed"}

    # -- routing ------------------------------------------------------------

    def route_after_structural(state: IngestionState) -> str:
        """Conditional edge after each structural node: continue, or fail.

        Routes to ``mark_failed`` when a permanent NodeError was recorded by the
        node that just ran (a structural node that failed terminally); a skipped
        duplicate short-circuits straight to ``persist`` (which no-ops); otherwise
        the named continuation node runs.
        """
        if _has_permanent_error(state):
            return "mark_failed"
        return "__continue__"

    def make_structural_router(continue_to: str) -> Any:
        def router(state: IngestionState) -> str:
            decision = route_after_structural(state)
            return continue_to if decision == "__continue__" else decision

        return router

    # -- assemble -----------------------------------------------------------

    graph: StateGraph[IngestionState, Any, IngestionState, IngestionState] = StateGraph(
        IngestionState
    )
    graph.add_node("fetch", fetch)
    graph.add_node("extract_text", extract_text)
    graph.add_node("chunk", chunk)
    graph.add_node("embed", embed)
    graph.add_node("extract_metadata", extract_metadata)
    graph.add_node("extract_entities", extract_entities)
    graph.add_node("classify_topics", classify_topics)
    graph.add_node("extract_events", extract_events)
    graph.add_node("persist", persist)
    graph.add_node("mark_failed", mark_failed)

    graph.add_edge(START, "fetch")

    # Structural nodes: conditional edge -> next | mark_failed.
    graph.add_conditional_edges(
        "fetch",
        make_structural_router("extract_text"),
        {"extract_text": "extract_text", "mark_failed": "mark_failed"},
    )
    graph.add_conditional_edges(
        "extract_text",
        make_structural_router("chunk"),
        {"chunk": "chunk", "mark_failed": "mark_failed"},
    )
    graph.add_conditional_edges(
        "chunk",
        make_structural_router("embed"),
        {"embed": "embed", "mark_failed": "mark_failed"},
    )
    graph.add_conditional_edges(
        "embed",
        make_structural_router("extract_metadata"),
        {"extract_metadata": "extract_metadata", "mark_failed": "mark_failed"},
    )

    # Enrichment nodes: unconditional linear edges (partial-success → continue).
    graph.add_edge("extract_metadata", "extract_entities")
    graph.add_edge("extract_entities", "classify_topics")
    graph.add_edge("classify_topics", "extract_events")
    graph.add_edge("extract_events", "persist")

    graph.add_edge("persist", END)
    graph.add_edge("mark_failed", END)

    return graph.compile()


# ---------------------------------------------------------------------------
# Persist helpers (module-level so they are unit-reachable + keep persist short).
# ---------------------------------------------------------------------------


async def _build_competitor_lookup(session: AsyncSession) -> dict[str, uuid.UUID]:
    """Map lowercased competitor name + each alias -> ``competitors.id``.

    Built once per persist so a metadata/event ``competitor_name`` resolves to
    ``competitor_id`` by exact (case-insensitive) name or alias match (Section
    4.1). Returns an empty map when no competitors are seeded.
    """
    rows = (await session.execute(select(Competitor))).scalars().all()
    lookup: dict[str, uuid.UUID] = {}
    for comp in rows:
        lookup[comp.name.strip().lower()] = comp.id
        for alias in comp.aliases or []:
            lookup[alias.strip().lower()] = comp.id
    return lookup


def _match_competitor(name: str | None, lookup: dict[str, uuid.UUID]) -> uuid.UUID | None:
    """Resolve a competitor name to an id via the prebuilt lookup, else None."""
    if not name:
        return None
    return lookup.get(name.strip().lower())


async def _persist_entities(
    session: AsyncSession,
    document_id: uuid.UUID,
    result: EntityExtractionResult | None,
    competitor_lookup: dict[str, uuid.UUID],
) -> int:
    """Delete-existing-then-insert ``extracted_entities`` for the document.

    Dedupes on the natural key ``(document_id, entity_type, normalized_name)`` (the
    ``uq_extracted_entities_doc_type_name`` constraint) by keeping the
    highest-confidence row per key, so the insert never trips the unique
    constraint inside the transaction.
    """
    await session.execute(delete(ExtractedEntity).where(ExtractedEntity.document_id == document_id))
    if result is None or not result.entities:
        return 0

    # Collapse duplicates on the natural key (keep max confidence).
    best: dict[tuple[str, str], ExtractedEntity] = {}
    for ent in result.entities:
        key = (ent.entity_type, ent.normalized_name.strip().lower())
        candidate = ExtractedEntity(
            document_id=document_id,
            entity_type=ent.entity_type,
            name=ent.name,
            normalized_name=ent.normalized_name.strip().lower(),
            # Match on the canonical ``normalized_name`` — that is the form the
            # competitor lookup is keyed by (lowercased name + aliases), so the
            # surface ``name`` (e.g. "Marqeta, Inc.") would miss matches the
            # normalized form ("marqeta") resolves.
            competitor_id=_match_competitor(ent.normalized_name, competitor_lookup),
            confidence=Decimal(str(round(ent.confidence, 3))),
            mention_count=ent.mention_count,
        )
        existing = best.get(key)
        if existing is None or candidate.confidence > existing.confidence:
            best[key] = candidate

    session.add_all(list(best.values()))
    await session.flush()
    return len(best)


async def _persist_topics(
    session: AsyncSession,
    document_id: uuid.UUID,
    result: TopicClassificationResult | None,
) -> int:
    """Delete-existing-then-insert ``document_topics``; map name -> seeded id.

    Drops assignments below :data:`TOPIC_CONFIDENCE_THRESHOLD` (Section 4.1) and
    maps each closed-taxonomy ``topic_name`` to the ``topics.id`` seeded by
    migration 0004 (a name with no seeded row is skipped, never invented).
    """
    await session.execute(delete(DocumentTopic).where(DocumentTopic.document_id == document_id))
    if result is None or not result.topics:
        return 0

    name_to_id = {
        topic.name: topic.id for topic in (await session.execute(select(Topic))).scalars().all()
    }

    seen: set[uuid.UUID] = set()
    rows: list[DocumentTopic] = []
    for assignment in result.topics:
        if assignment.confidence < TOPIC_CONFIDENCE_THRESHOLD:
            continue
        topic_id = name_to_id.get(assignment.topic_name)
        if topic_id is None or topic_id in seen:
            continue
        seen.add(topic_id)
        rows.append(
            DocumentTopic(
                document_id=document_id,
                topic_id=topic_id,
                confidence=Decimal(str(round(assignment.confidence, 3))),
            )
        )
    session.add_all(rows)
    await session.flush()
    return len(rows)


async def _persist_events(
    session: AsyncSession,
    document_id: uuid.UUID,
    result: EventExtractionResult | None,
    competitor_lookup: dict[str, uuid.UUID],
) -> int:
    """Delete-existing-then-insert ``events``; stamp payload ``schema_version``.

    Every persisted ``payload`` jsonb carries ``schema_version`` (§11) so a future
    schema change is detectable in stored rows. ``event_date`` is parsed from the
    (text-present) ISO string, else null.
    """
    await session.execute(delete(Event).where(Event.document_id == document_id))
    if result is None or not result.events:
        return 0

    rows: list[Event] = []
    for ev in result.events:
        payload: dict[str, Any] = ev.payload.model_dump(exclude_none=True)
        payload["schema_version"] = EXTRACTION_SCHEMA_VERSION
        rows.append(
            Event(
                document_id=document_id,
                competitor_id=_match_competitor(ev.competitor_name, competitor_lookup),
                event_type=ev.event_type,
                title=ev.title,
                summary=ev.summary,
                event_date=_parse_event_date(ev.event_date),
                confidence=Decimal(str(round(ev.confidence, 3))),
                payload=payload,
            )
        )
    session.add_all(rows)
    await session.flush()
    return len(rows)


def _enrichment_failure(state: IngestionState, node: str, exc: BaseException) -> dict[str, Any]:
    """Record a partial-success failure for an enrichment node and continue.

    Appends a permanent :class:`~app.agents.types.NodeError` to ``state["errors"]``
    and returns the node's empty slice — the graph continues to ``persist``
    (Section 4.1 partial-success). The structural router never sees this state, so
    the permanent flag here does NOT route to ``mark_failed``.
    """
    error = make_node_error(node=node, message=str(exc), error_type="permanent")
    logger.warning("ingestion.enrichment_failed", node=node, error=str(exc))
    existing = list(state.get("errors", []))
    existing.append(error)
    return {"errors": existing}


# ---------------------------------------------------------------------------
# Convenience runner (the worker + the integration test call this).
# ---------------------------------------------------------------------------


async def run_ingestion(
    provider: LLMProvider,
    session: AsyncSession,
    raw_document: RawDocument,
    *,
    source_id: uuid.UUID,
    trace_id: str | None = None,
    ingestion_run_id: uuid.UUID | None = None,
) -> IngestionResult:
    """Run the ingestion graph on one document and return a typed result.

    Builds a fresh graph bound to ``provider`` + ``session``, invokes it on the
    ``raw_document``, and returns an :class:`IngestionResult`. The caller owns the
    transaction: on a non-failed terminal status this commits, otherwise it
    commits the ``status='failed'`` marker (so the failure is durable) — both are
    a clean single-document unit of work.

    ``trace_id`` defaults to a fresh UUID v4 (the per-document trace, §7.1.3); it
    is the value written to every ``llm_calls.trace_id`` for this run.
    """
    resolved_trace = coerce_trace_id_to_uuid(trace_id or str(uuid.uuid4()))
    graph = build_ingestion_graph(provider, session, ingestion_run_id=ingestion_run_id)
    initial: IngestionState = {
        "raw_document": raw_document,
        "source_id": str(source_id),
        "trace_id": resolved_trace,
        "errors": [],
    }
    return await _invoke_and_commit(graph, session, initial)


async def run_ingestion_for_document(
    provider: LLMProvider,
    session: AsyncSession,
    document_id: uuid.UUID,
    *,
    source_id: uuid.UUID,
    trace_id: str | None = None,
    ingestion_run_id: uuid.UUID | None = None,
) -> IngestionResult:
    """Run the ingestion graph on an already-persisted ``pending`` document row.

    This is the ARQ ``ingest_document`` entry point (P2.7): ``run_source_ingestion``
    has already inserted a ``pending`` ``documents`` row, and this drives the same
    9-node graph over it. It reconstructs a :class:`RawDocument` from the row (so
    chunk/embed/extract see the same ``title`` + ``body_markdown``) and builds the
    graph with ``existing_document_id`` set, so ``fetch`` CLAIMS the row by id
    instead of deduping a fresh document on ``content_hash`` (the row already
    exists — the worker job owns it).

    Composition with the connector path: identical graph, identical persist,
    identical idempotency (a redelivered job that finds the row ``processed`` is a
    no-op; persist is delete-then-insert by ``document_id``). The only difference
    is the ``fetch`` entry, kept entirely inside this module so the worker never
    re-implements pipeline logic.

    Raises ``RuntimeError`` if ``document_id`` does not name a row.
    """
    document = await session.get(Document, document_id)
    if document is None:
        raise RuntimeError(f"ingest_document: documents row {document_id} not found")

    raw_document = _raw_document_from_row(document)
    resolved_trace = coerce_trace_id_to_uuid(trace_id or str(uuid.uuid4()))
    graph = build_ingestion_graph(
        provider,
        session,
        ingestion_run_id=ingestion_run_id,
        existing_document_id=document_id,
    )
    initial: IngestionState = {
        "raw_document": raw_document,
        "source_id": str(source_id),
        "trace_id": resolved_trace,
        "document_id": str(document_id),
        "errors": [],
    }
    return await _invoke_and_commit(graph, session, initial)


def _raw_document_from_row(document: Document) -> RawDocument:
    """Reconstruct the graph-facing :class:`RawDocument` from a persisted row.

    ``documents`` does not store the connector-scoped ``external_id`` or
    ``source_name`` (they are not pipeline-load-bearing — ``fetch`` claims the row
    by id and the body/title drive every downstream node), so those are filled
    with stable, derived placeholders. ``competitor_name`` is re-derived by the
    metadata-extraction node, so ``None`` here is correct.
    """
    return RawDocument(
        external_id=f"doc:{document.id}",
        doc_type=cast("Any", document.doc_type),
        source_name="persisted",
        title=document.title,
        # Pydantic coerces the stored str URL back to AnyUrl on validation (see
        # RawDocument.url's docstring); cast to satisfy the static signature.
        url=cast("Any", document.url or f"https://pathword.local/doc/{document.id}"),
        published_at=document.published_at,
        competitor_name=None,
        body_markdown=document.raw_text,
        is_synthetic=document.is_synthetic,
    )


async def _invoke_and_commit(
    graph: CompiledStateGraph[IngestionState, Any, IngestionState, IngestionState],
    session: AsyncSession,
    initial: IngestionState,
) -> IngestionResult:
    """Invoke the compiled graph, commit the unit of work, and tally artifacts.

    Shared by :func:`run_ingestion` (connector path) and
    :func:`run_ingestion_for_document` (worker path). The caller's transaction is
    committed here so one document is durable as a unit (processed artifacts, or
    the ``status='failed'`` marker). On rollback the worker retries the whole job
    (idempotent on ``content_hash`` / by ``document_id``).
    """
    final_state = cast("IngestionState", await graph.ainvoke(initial))

    status = final_state.get("status", "failed")
    errors = final_state.get("errors", [])
    document_id = uuid.UUID(final_state["document_id"]) if final_state.get("document_id") else None

    await session.commit()

    counts = await _count_artifacts(session, document_id) if document_id else (0, 0, 0, 0)
    return IngestionResult(
        document_id=document_id,
        status=status,
        chunk_count=counts[0],
        entity_count=counts[1],
        topic_count=counts[2],
        event_count=counts[3],
        errors=errors,
    )


async def _count_artifacts(
    session: AsyncSession, document_id: uuid.UUID
) -> tuple[int, int, int, int]:
    """Return (chunks, entities, topics, events) row counts for the document."""
    from sqlalchemy import func

    from app.models.document_chunk import DocumentChunk

    async def _count(model: type[Any]) -> int:
        result = await session.execute(
            select(func.count()).select_from(model).where(model.document_id == document_id)
        )
        return int(result.scalar_one())

    return (
        await _count(DocumentChunk),
        await _count(ExtractedEntity),
        await _count(DocumentTopic),
        await _count(Event),
    )


__all__ = [
    "AGENT_NAME",
    "EXTRACTION_MAX_TOKENS",
    "IngestionState",
    "IngestionResult",
    "build_ingestion_graph",
    "run_ingestion",
    "run_ingestion_for_document",
    "compute_content_hash",
]
