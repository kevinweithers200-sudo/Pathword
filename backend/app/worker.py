"""ARQ ``WorkerSettings`` — the single job registry that drives ingestion (P2.7).

This is the orchestration layer between the admin API (P2.8, which triggers a
run) and the per-document pipeline (P2.6, ``ingestion_pipeline``). It defines the
two on-demand jobs the MVP ingestion path needs and the one ``WorkerSettings``
class the ``worker`` compose service runs via ``arq app.worker.WorkerSettings``
(§3.5, §4.0 "ARQ job registry").

Jobs
----
``run_source_ingestion(source_id, run_id=None, limit=None, since=None)`` — the
**fan-out** job. Resolves the source's ``source_key`` through
``CONNECTOR_REGISTRY``, streams ``RawDocument``s via
``connector.fetch(since=<watermark|since>)``, dedupes on
``documents.content_hash``, inserts ``pending`` ``documents`` rows, ADOPTS the
admin-created ``ingestion_runs`` row when ``run_id`` is supplied (else creates one
— create-if-absent), records ``docs_discovered`` + ``stats.skipped_duplicates``,
and enqueues one ``ingest_document`` job per new pending row. ``limit`` caps the
fan-out to that many NEW documents (§7.8.1); ``since`` overrides the incremental
watermark (§7.8.1). The run-row-creation boundary is reconciled with the P2.8
admin API: the endpoint creates the ``running`` row up front (to return its id
synchronously and enforce the 409 active-run guard atomically) and passes
``run_id`` here, so the fan-out adopts rather than double-creating.

``ingest_document(run_id, document_id)`` — the **per-document** job. Drives the
P2.6 graph over the pending row (``run_ingestion_for_document``), then atomically
advances the run's ``docs_ingested``/``docs_failed`` counters and, when the last
document of the run finishes, flips the run to its terminal ``status``.

Run lifecycle (§7.8.2)
----------------------
``running → completed | failed``. A run is ``running`` from the moment the fan-out
creates it until every discovered document's ``ingest_document`` has finished;
``completed`` is the single terminal success state **even when individual
documents failed** (per-document failures are surfaced via ``docs_failed`` +
``stats.failed_docs`` — there is deliberately no ``completed_with_errors``).
``failed`` means the fan-out job itself aborted (its cause lands on
``error_detail``). Because the per-document jobs run concurrently and async, the
run is marked ``completed`` by whichever ``ingest_document`` observes
``docs_ingested + docs_failed >= docs_discovered`` — via an atomic conditional
``UPDATE ... WHERE finished_at IS NULL`` so exactly one job wins the flip and the
mark is race-free (the fan-out with zero discovered docs completes the run
itself).

Watermark
---------
Incremental runs fetch ``since=<finished_at of the most recent COMPLETED
ingestion_runs row for this source>`` (falling back to that run's ``started_at``
if it never finished-stamped, and ``None`` — full backfill — when the source has
no prior completed run). Documents are yielded in ascending ``published_at``, so
the next run's watermark advances past everything this run ingested.

Concurrency
-----------
The shared ``ingestion_runs`` counter columns are bumped with SQL expressions
(``docs_ingested = docs_ingested + 1``), never read-modify-write, so concurrent
``ingest_document`` jobs cannot lose a count. Each counter bump + completion flip
runs in its own short-lived committing session, independent of the document's own
transaction.

Phase-4 agent jobs (§4.0 trigger matrix, §4.3-4.6)
--------------------------------------------------
After a document's events persist, ``_enqueue_event_followups`` enqueues
``evaluate_alert_rules`` for every event and ``assess_event_impact`` for qualifying
events (§4.4 confidence/type gate) — driving ``alert_agent`` / ``intelligence_agent``.
The four agent jobs (``assess_event_impact``, ``evaluate_alert_rules``,
``detect_trends``, ``compose_daily_briefing``) are registered in ``WorkerSettings``,
with ``detect_trends`` (hourly) and ``compose_daily_briefing`` (06:00 UTC) on
``cron_jobs``; ``detect_trends`` alert-evaluates each new trend. The
``sweep_stalled_work`` / ``prune_orphaned_checkpoints`` crons remain Phase 6.

This module imports the provider **ABC / factory** only (never ``openai``) and no
model-name literal, keeping the §3.7 lint confined to ``app/llm``; it does not
import ``langgraph`` (that lives in ``app/agents``) — it composes the pipeline
exclusively through ``run_ingestion_for_document``.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any
from typing import cast as type_cast

from arq import cron
from arq.connections import RedisSettings
from arq.worker import func as arq_func
from sqlalchemy import CursorResult, Text, bindparam, cast, func, select, update
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.exc import IntegrityError

from app.agents.alert_agent import run_alert_evaluation
from app.agents.ingestion_pipeline import (
    compute_content_hash,
    run_ingestion_for_document,
)
from app.agents.intelligence_agent import (
    QUALIFYING_EVENT_TYPES,
    QUALIFYING_MIN_CONFIDENCE,
    run_intelligence,
    run_trend_intelligence,
)
from app.agents.summarization_agent import run_briefing
from app.agents.trend_agent import run_trend_detection
from app.agents.types import NodeError
from app.core.config import get_settings
from app.core.db import dispose_engine, get_sessionmaker, init_engine
from app.core.logging import configure_logging, get_logger
from app.core.worker_metrics import (
    record_cron_success,
    record_ingestion,
    sample_queue_depth,
    start_worker_metrics_server,
)
from app.ingestion.connectors import CONNECTOR_REGISTRY
from app.llm import SqlAlchemyLLMCallRecorder, get_provider, reset_provider
from app.models.document import Document
from app.models.event import Event
from app.models.ingestion_run import IngestionRun
from app.models.source import Source

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

    from app.ingestion.connectors.base import RawDocument
    from app.llm.provider import LLMProvider

logger = get_logger(__name__)

# Global ARQ job timeout — the ceiling for the fan-out job (run_source_ingestion),
# which is comparatively cheap (file reads + inserts). The per-document job
# (ingest_document) overrides this with its own GENEROUS per-function timeout (see
# _INGEST_DOC_HARD_TIMEOUT_SECONDS) because it is LLM-bound, so the two jobs keep
# independent budgets rather than sharing one ceiling.
_JOB_TIMEOUT_SECONDS = 120

# Per-document ARQ HARD timeout (a backstop, NOT the normal exit). One document is
# LLM-bound: FOUR structured complete_structured calls (metadata, entities, topics,
# events) + ONE embedding batch (the models resolve inside the provider from
# ModelRole — never named here), each with the provider's own per-attempt cap and
# the graph's retry-with-backoff. This is ARQ's own default (300s) and sits
# comfortably ABOVE the internal soft budget below, so in normal operation the
# soft budget (which self-heals — see ingest_document) always fires FIRST. The hard
# timeout only matters if ingest_document itself wedges OUTSIDE the soft-budget
# block (it should never be reached); when it does fire, arq 0.28 on Python 3.12
# does NOT retry it (asyncio.wait_for raises TimeoutError, which is not a
# CancelledError subclass, so it hits arq's fail branch — see CRITICAL C1) — hence
# the soft budget is the real protection and this is purely a last-resort cap.
_INGEST_DOC_HARD_TIMEOUT_SECONDS = 300

# Internal SOFT per-document budget (CRITICAL C1). ingest_document wraps the graph
# run in ``asyncio.timeout(SOFT_DOC_BUDGET_SECONDS)``; on expiry it self-heals — it
# marks the doc ``failed`` (timeout), atomically bumps ``docs_failed``, and runs the
# completion flip — then RETURNS NORMALLY (the arq job SUCCEEDS). This converts a
# slow doc into a clean ``failed`` doc that advances the run counter, instead of a
# hard arq-kill that strands the row in ``pending`` and never bumps the counter
# (which would leave docs_ingested+docs_failed < docs_discovered forever, so the
# run never flips to terminal — the P2.9 "150/150, zero stuck" DoD breaker). Sits
# comfortably under _INGEST_DOC_HARD_TIMEOUT_SECONDS so it always wins the race.
# Module-level (not a closure) so a test can monkeypatch it to a tiny value and
# exercise the self-heal path deterministically without a real slow LLM.
SOFT_DOC_BUDGET_SECONDS = 240

# NFR-4 pins worker concurrency at 8 in-flight jobs (§2, §4): with four structured
# LLM calls + one embedding batch per document this bounds peak OpenAI concurrency
# and DB connections from the worker. ARQ runs at most this many job coroutines at
# once.
_MAX_JOBS = 8

# Retain each ARQ job result in Redis for 7 days (§4.0: the result record is the
# dead-letter inspection surface, retained for 7 days) so a failed run/doc is
# inspectable after the fact.
_KEEP_RESULT_SECONDS = 7 * 24 * 60 * 60


def _jsonb_path(key: str) -> Any:
    """A ``text[]`` path literal for ``jsonb_set`` (e.g. ``key`` -> ``ARRAY['key']``).

    ``jsonb_set``'s 2nd argument is ``text[]``; a bare Python string binds as
    ``varchar`` and Postgres rejects ``jsonb_set(jsonb, varchar, ...)``. Casting to
    ``text[]`` selects the right overload.
    """
    return cast([key], ARRAY(Text))


def _jsonb(value: Any) -> Any:
    """A bound ``jsonb`` parameter carrying the *Python object* ``value``.

    The asyncpg ``jsonb`` codec serializes the bound Python value itself (it calls
    ``json.dumps`` under the hood), so ``value`` MUST be the raw object (list /
    dict / int) — pre-serializing with ``json.dumps`` here would double-encode it
    into a jsonb *string* (e.g. ``"[]"`` instead of ``[]``).
    """
    return bindparam(None, value, type_=JSONB)


def _jsonb_append(base: Any, key: str, item: Any) -> Any:
    """``jsonb_set(base, '{key}', COALESCE(base[key], '[]'::jsonb) || [item], true)``.

    Appends ``item`` as one element onto the array at the ORIGINAL column's
    ``stats[key]`` (treating a missing/NULL key as an empty array via
    ``jsonb_build_array()`` — a pure-SQL empty ``[]``, no binding to mis-encode),
    writing the result into ``base``. ``base`` is the ``stats`` column for a single
    append, or a prior ``jsonb_set`` expression on it so two appends in one UPDATE
    compose (different keys never read each other's pending write, so reading the
    original column is correct). ``item`` is bound as a jsonb Python object and
    wrapped in a one-element jsonb array so ``||`` appends rather than merges.

    The race-critical run state (``docs_ingested`` / ``docs_failed``) is plain SQL
    counter expressions; these append-only ``stats`` arrays are best-effort
    progress detail (§7.8.2).
    """
    existing = func.coalesce(IngestionRun.stats[key], func.jsonb_build_array())
    return func.jsonb_set(base, _jsonb_path(key), existing.op("||")(_jsonb([item])), True)


def _jsonb_array_append(key: str, item: Any) -> Any:
    """Append ``item`` to ``stats[key]`` (the single-append case). See ``_jsonb_append``."""
    return _jsonb_append(IngestionRun.stats, key, item)


def _jsonb_counter_incr(base: Any, key: str) -> Any:
    """``jsonb_set(base, '{key}', to_jsonb(COALESCE(stats[key], 0) + 1), true)``.

    Increments the integer counter at the ORIGINAL column's ``stats[key]`` (a
    missing/NULL key counts as 0 via ``COALESCE``), writing the result into
    ``base`` (the ``stats`` column, or a prior ``jsonb_set`` expression so it
    composes with appends in one UPDATE — see ``_jsonb_append``). The current value
    is read from the original column with ``->>`` cast to ``int`` so a concurrent
    job's pending write is never observed; the race-critical run counters are still
    the plain ``docs_*`` columns, so this best-effort jsonb counter (e.g.
    ``enrichment_degraded_docs``, I2) is progress detail only.
    """
    current = func.coalesce(IngestionRun.stats[key].as_integer(), 0)
    return func.jsonb_set(base, _jsonb_path(key), func.to_jsonb(current + 1), True)


# ---------------------------------------------------------------------------
# Startup / shutdown — engine + provider lifecycle.
# ---------------------------------------------------------------------------


async def on_startup(ctx: dict[str, Any]) -> None:
    """Initialize logging, the async engine/sessionmaker, and the LLM provider.

    The provider is constructed with a :class:`SqlAlchemyLLMCallRecorder` bound to
    the worker's sessionmaker, so every LLM call the pipeline makes writes its
    ``llm_calls`` row on its own short-lived transaction (telemetry never rides
    the document's unit of work). Both are stashed on ``ctx`` for the jobs.
    """
    configure_logging()
    init_engine()
    sessionmaker = get_sessionmaker()
    # A fresh provider singleton wired to the DB recorder (drop any stale one a
    # prior worker process in the same interpreter may have created).
    reset_provider()
    provider = get_provider(SqlAlchemyLLMCallRecorder(sessionmaker=sessionmaker))
    ctx["provider"] = provider
    # §12: expose the worker's Prometheus metrics on :9191 (scraped by the
    # observability profile; best-effort — never blocks startup).
    start_worker_metrics_server(get_settings().worker_metrics_port)
    logger.info(
        "worker.startup",
        max_jobs=_MAX_JOBS,
        job_timeout_s=_JOB_TIMEOUT_SECONDS,
        ingest_doc_hard_timeout_s=_INGEST_DOC_HARD_TIMEOUT_SECONDS,
        soft_doc_budget_s=SOFT_DOC_BUDGET_SECONDS,
    )


async def on_shutdown(ctx: dict[str, Any]) -> None:
    """Dispose the async engine (and drop the provider singleton) on shutdown."""
    await dispose_engine()
    reset_provider()
    logger.info("worker.shutdown")


async def on_job_start(ctx: dict[str, Any]) -> None:
    """Sample the arq queue depth at each job start (§12, best-effort gauge)."""
    redis = ctx.get("redis")
    if redis is not None:
        await sample_queue_depth(redis)


# ---------------------------------------------------------------------------
# Job: run_source_ingestion — the fan-out.
# ---------------------------------------------------------------------------


async def run_source_ingestion(
    ctx: dict[str, Any],
    source_id: str,
    run_id: str | None = None,
    limit: int | None = None,
    since: str | None = None,
) -> dict[str, Any]:
    """Fan-out: discover a source's documents, insert pending rows, enqueue them.

    Steps (§7.8.1, §4.1):
    1. Load the ``sources`` row and resolve its connector via
       ``CONNECTOR_REGISTRY[source.source_key]``.
    2. Compute the incremental watermark from the most recent COMPLETED run
       (unless an explicit ``since`` override is supplied by the admin trigger).
    3. ADOPT the ``ingestion_runs`` row the admin endpoint created (when ``run_id``
       is given — §7.8.1: the API creates the ``running`` row so it can return the
       id synchronously and enforce the 409 active-run guard atomically), else
       create one and commit it (back-compat for a direct/test invocation). Either
       way the run is ``running`` and visible to the admin poller + per-doc jobs.
    4. Stream ``connector.fetch(since=watermark)``: dedupe on
       ``documents.content_hash`` (skip if a row already exists — counted in
       ``stats.skipped_duplicates``), else insert a ``pending`` row (SAVEPOINT-
       guarded so a concurrent duplicate insert cannot poison the transaction).
       When ``limit`` is set, the fan-out stops discovering after ``limit`` NEW
       documents (the §7.8.1 ``limit`` cap; duplicates do not count against it).
    5. Record ``docs_discovered`` and enqueue one ``ingest_document(run_id, id)``
       per new pending row.
    6. If nothing was discovered, mark the run ``completed`` immediately (no
       per-doc job will ever flip it).

    Args:
        run_id: Optional id of an existing ``running`` ``ingestion_runs`` row to
            adopt (the admin-API path). Omitted -> create the row here.
        limit: Optional cap on the number of NEW documents to fan out (§7.8.1).
            ``0`` is a valid no-op (discover nothing, complete immediately).
        since: Optional ISO-8601 watermark override (§7.8.1). When ``None`` the
            incremental watermark from the last completed run is used.

    Returns a small summary dict (also the ARQ job result) with the ``run_id``,
    ``docs_discovered`` and ``skipped_duplicates`` counts.
    """
    sid = uuid.UUID(source_id)
    explicit_since = datetime.fromisoformat(since) if since else None
    sessionmaker = get_sessionmaker()
    redis = ctx["redis"]

    async with sessionmaker() as session:
        source = await session.get(Source, sid)
        if source is None:
            raise RuntimeError(f"run_source_ingestion: source {sid} not found")

        connector_cls = CONNECTOR_REGISTRY.get(source.source_key)
        if connector_cls is None:
            raise RuntimeError(
                f"run_source_ingestion: no connector registered for source_key "
                f"{source.source_key!r} (known: {sorted(CONNECTOR_REGISTRY)})"
            )
        connector = connector_cls()
        source_key = source.source_key

        # An explicit ``since`` from the admin trigger overrides the incremental
        # watermark; otherwise advance from the last completed run.
        watermark = explicit_since or await _latest_watermark(session, sid)

        # Adopt the admin-created run row (create-if-absent for the direct/test
        # path). The endpoint already created + committed the ``running`` row and
        # enforced the 409 guard, so here we only validate/ensure it exists.
        rid = await _adopt_or_create_run(session, sid, run_id)
        await session.commit()

    logger.info(
        "ingestion.run_started",
        run_id=str(rid),
        source_id=str(sid),
        source_key=source_key,
        since=watermark.isoformat() if watermark else None,
        limit=limit,
    )

    # Everything from discovery onward is guarded: a failure here is a fan-out
    # abort, so the run is stamped ``failed`` (§7.8.2: "failed means the fan-out
    # job itself aborted, with the cause in error_detail") and re-raised for ARQ
    # to retry. Without this a discovery error would orphan the run at ``running``.
    try:
        new_document_ids: list[uuid.UUID] = []
        skipped_duplicates = 0

        async with sessionmaker() as session:
            # ``limit=0`` is an explicit no-op fan-out; skip discovery entirely.
            if limit is None or limit > 0:
                async for raw in connector.fetch(watermark):
                    outcome = await _insert_pending_if_new(session, raw, sid)
                    if outcome is None:
                        skipped_duplicates += 1
                    else:
                        new_document_ids.append(outcome)
                        # §7.8.1 ``limit`` cap on the fan-out (new docs only).
                        if limit is not None and len(new_document_ids) >= limit:
                            break
            await session.commit()

        discovered = len(new_document_ids)

        # Record discovery counts on the run (skipped count into stats).
        async with sessionmaker() as session:
            await session.execute(
                update(IngestionRun)
                .where(IngestionRun.id == rid)
                .values(
                    docs_discovered=discovered,
                    stats=func.jsonb_set(
                        IngestionRun.stats,
                        _jsonb_path("skipped_duplicates"),
                        _jsonb(skipped_duplicates),
                        True,
                    ),
                )
            )
            await session.commit()

        # Enqueue one per-document job; the unique job id keeps a redelivered
        # fan-out from double-enqueuing the same document.
        for document_id in new_document_ids:
            await redis.enqueue_job(
                "ingest_document",
                str(rid),
                str(document_id),
                _job_id=f"ingest_document:{rid}:{document_id}",
            )
    except Exception as exc:  # noqa: BLE001 — mark the run failed, then re-raise
        await _mark_run_failed(sessionmaker, rid, str(exc))
        logger.error("ingestion.run_fanout_failed", run_id=str(rid), error=str(exc))
        raise

    # No documents discovered -> no per-doc job will ever complete the run, so
    # complete it here (terminal success, zero docs).
    if discovered == 0:
        await _try_complete_run(sessionmaker, rid)

    logger.info(
        "ingestion.run_fanned_out",
        run_id=str(rid),
        docs_discovered=discovered,
        skipped_duplicates=skipped_duplicates,
    )
    return {
        "run_id": str(rid),
        "docs_discovered": discovered,
        "skipped_duplicates": skipped_duplicates,
    }


# ---------------------------------------------------------------------------
# Job: ingest_document — the per-document pipeline driver.
# ---------------------------------------------------------------------------


async def ingest_document(ctx: dict[str, Any], run_id: str, document_id: str) -> dict[str, Any]:
    """Run the P2.6 pipeline over one pending document and advance run counters.

    Drives ``run_ingestion_for_document`` (which commits the document's own unit
    of work — artifacts on success, the ``status='failed'`` marker on a structural
    failure), then in a SEPARATE committing session atomically bumps the run's
    ``docs_ingested`` (terminal ``processed``/``skipped``) or ``docs_failed``
    (terminal ``failed``) counter via a SQL expression, records a ``failed_docs``
    entry on failure, and attempts the terminal completion flip.

    Self-healing soft timeout (CRITICAL C1)
    ---------------------------------------
    The graph run is wrapped in an INTERNAL soft budget
    (``asyncio.timeout(SOFT_DOC_BUDGET_SECONDS)``). If a document's graph (four
    reasoning extractions + an embedding batch + in-node retries, possibly under a
    429 storm) overruns the budget, the soft ``TimeoutError`` cancels the graph's
    session (session A rolls back, leaving the row ``pending``). We then open a
    FRESH session, mark the doc ``failed`` with a timeout note, atomically bump
    ``docs_failed``, run the completion flip, and RETURN NORMALLY — the arq job
    SUCCEEDS. This converts a slow doc into a clean ``failed`` doc that ADVANCES the
    run, instead of letting the arq HARD ``job_timeout`` cancel the job (which arq
    0.28 on Python 3.12 does NOT retry — see ``_INGEST_DOC_HARD_TIMEOUT_SECONDS``)
    and strand the row in ``pending`` with the counter unbumped (which would leave
    ``docs_ingested + docs_failed < docs_discovered`` forever, so the completion
    flip never fires and the run is stuck ``running`` — the P2.9 "150/150, zero
    stuck" DoD breaker, with no P4 sweeper to recover it).

    Net invariant: EVERY ingest_document outcome — processed | structural-failure |
    enrichment-degraded | timeout — bumps EXACTLY ONE run counter, so the run always
    reaches a terminal status.

    After a successful persist, enqueues the Phase-4 follow-up jobs for each new
    event — see the ``TODO(P4)`` seam below.

    Note on operator observability: every counter bump and the completion flip run
    as ``UPDATE``s on ``ingestion_runs``, and ``updated_at`` is owned by the
    per-table ``set_updated_at`` trigger (migration 0002), so the run's
    ``updated_at`` advances on every bump. A P2.9 operator script can therefore
    detect a stalled run by ``updated_at`` staleness (the full reconcile sweep is
    P2.9/P4).

    Returns the per-document outcome dict (also the ARQ job result).
    """
    rid = uuid.UUID(run_id)
    did = uuid.UUID(document_id)
    sessionmaker = get_sessionmaker()
    provider: LLMProvider = ctx.get("provider") or get_provider(
        SqlAlchemyLLMCallRecorder(sessionmaker=sessionmaker)
    )
    trace_id = str(uuid.uuid4())
    started = time.perf_counter()

    try:
        async with asyncio.timeout(SOFT_DOC_BUDGET_SECONDS):
            async with sessionmaker() as session:
                source_id = await _source_id_for_run(session, rid)
                result = await run_ingestion_for_document(
                    provider,
                    session,
                    did,
                    source_id=source_id,
                    trace_id=trace_id,
                    ingestion_run_id=rid,
                )
    except TimeoutError:
        # Soft budget exceeded: the graph's session was cancelled/rolled back, so
        # the doc row is back to ``pending``. Self-heal on a FRESH session — mark it
        # ``failed`` (timeout), bump ``docs_failed``, flip the run — then return
        # normally so the arq job SUCCEEDS (CRITICAL C1).
        record_ingestion("failed", time.perf_counter() - started)
        return await _handle_doc_timeout(sessionmaker, rid, did, trace_id)

    failed = result.status == "failed"
    # §12: record this document's outcome + pipeline latency (best-effort gauge).
    record_ingestion("failed" if failed else "ingested", time.perf_counter() - started)
    # A doc that persisted ``processed`` but carries enrichment NodeErrors is an
    # enrichment-DEGRADED success (partial-success contract: empty entities/topics/
    # events from an exhausted-retry 429 storm). It still counts as ``docs_ingested``
    # — but is invisible at the run level unless surfaced, so we tally it in
    # ``stats.enrichment_degraded_docs`` for run-level diagnosability (IMPORTANT I2).
    enrichment_degraded = not failed and result.status == "processed" and bool(result.errors)

    # Atomic counter bump (SQL expression — never read-modify-write, so concurrent
    # ingest_document jobs cannot lose a count) + best-effort stats append, in one
    # UPDATE. The trace_id is recorded for every document; on failure the
    # counter is docs_failed and a failed_docs entry is appended, else docs_ingested.
    async with sessionmaker() as session:
        values: dict[str, Any] = {}
        # Always record this document's trace id (one append).
        stats_expr = _jsonb_array_append("trace_ids", trace_id)
        if failed:
            detail = "; ".join(f"{e['node']}: {e['message']}" for e in result.errors)
            last_error = result.errors[-1] if result.errors else None
            failed_entry = {
                "document_id": str(did),
                "stage": last_error["node"] if last_error else "unknown",
                "code": _failed_doc_code(last_error),
                "message": detail[:500],
            }
            values["docs_failed"] = IngestionRun.docs_failed + 1
            # Fold the failed_docs append onto the trace_ids append so both land in
            # one UPDATE (each append over the base ``stats`` independently would
            # clobber the other — ``_jsonb_append`` composes over a prior expr).
            stats_expr = _jsonb_append(stats_expr, "failed_docs", failed_entry)
        else:
            values["docs_ingested"] = IngestionRun.docs_ingested + 1
            if enrichment_degraded:
                # Run-level visibility for a 429-degraded doc (I2): bump a count and
                # record the document_id, both folded onto the trace_ids append so
                # all three land in one UPDATE. The doc stays ``processed`` (the
                # partial-success contract is unchanged); this is diagnostics only.
                stats_expr = _jsonb_counter_incr(stats_expr, "enrichment_degraded_docs")
                stats_expr = _jsonb_append(stats_expr, "enrichment_degraded_document_ids", str(did))
        values["stats"] = stats_expr
        await session.execute(update(IngestionRun).where(IngestionRun.id == rid).values(**values))
        await session.commit()

    # Phase-4 follow-up seam (§4.0 trigger matrix, §4.1 persist note): for each
    # new event this document produced, enqueue the impact + alert jobs. Their
    # consumers (intelligence_agent / alert_agent) are Phase 4, so this is a
    # named, marked seam — NOT wired now.
    if not failed and result.event_count > 0 and result.document_id is not None:
        await _enqueue_event_followups(ctx, result.document_id)

    # Attempt the terminal completion flip (race-safe; only the last job wins).
    completed = await _try_complete_run(sessionmaker, rid)

    logger.info(
        "ingestion.document_done",
        run_id=run_id,
        document_id=document_id,
        status=result.status,
        chunks=result.chunk_count,
        events=result.event_count,
        enrichment_degraded=enrichment_degraded,
        run_completed=completed,
        trace_id=trace_id,
    )
    return {
        "document_id": document_id,
        "status": result.status,
        "chunk_count": result.chunk_count,
        "event_count": result.event_count,
        "enrichment_degraded": enrichment_degraded,
    }


def _failed_doc_code(error: NodeError | None) -> str:
    """A coarse machine code for a ``stats.failed_docs`` entry (§7.8.2 ``code``).

    Reconciliation note #3 (P2.7 review): §7.8.2 documents a ``code`` on each
    ``failed_docs`` entry, but the worker only had ``{document_id, stage,
    message}``. The pipeline's :class:`~app.agents.types.NodeError` does not carry
    a fine-grained error code (only ``error_type`` ∈ ``transient|permanent`` and
    the failing ``node``), so this derives a COARSE, stable code from the failing
    stage rather than fabricating a precise upstream code the system never
    produced. The LLM-backed enrichment/embedding stages map to
    ``LLM_UPSTREAM_ERROR`` (the §7.8.2 exemplar); the deterministic structural
    stages map to a per-stage ``<STAGE>_ERROR``; an unknown/empty error is
    ``UNKNOWN``.
    """
    if error is None:
        return "UNKNOWN"
    node = error["node"]
    # The stages whose failures are OpenAI-bound (embeddings + the four structured
    # extractions) — a failure here is an upstream LLM error (§7.8.2 exemplar).
    _LLM_STAGES = {
        "embed",
        "extract_metadata",
        "extract_entities",
        "classify_topics",
        "extract_events",
    }
    if node in _LLM_STAGES:
        return "LLM_UPSTREAM_ERROR"
    return f"{node.upper()}_ERROR"


async def _handle_doc_timeout(
    sessionmaker: async_sessionmaker[AsyncSession],
    run_id: uuid.UUID,
    document_id: uuid.UUID,
    trace_id: str,
) -> dict[str, Any]:
    """Self-heal a soft-budget timeout: mark the doc ``failed`` + advance the run.

    The graph's session was cancelled by the ``asyncio.timeout`` and rolled back
    (the row is back at ``pending``), so this opens a FRESH committing session to:
    1. Set the document ``status='failed'`` + a timeout ``error_detail``.
    2. Atomically bump ``docs_failed`` (SQL expression) and append a ``failed_docs``
       + ``trace_ids`` entry (one UPDATE), exactly as the normal failure path does.
    Then it runs the completion flip and returns the per-document result dict, so
    the arq job SUCCEEDS and the run keeps advancing (CRITICAL C1).
    """
    timeout_msg = (
        f"ingest_document exceeded the soft per-document budget "
        f"of {SOFT_DOC_BUDGET_SECONDS}s (timeout self-heal)"
    )
    logger.warning(
        "ingestion.document_timeout",
        run_id=str(run_id),
        document_id=str(document_id),
        soft_budget_s=SOFT_DOC_BUDGET_SECONDS,
        trace_id=trace_id,
    )

    # 1. Mark the document failed on a fresh session (the graph's was rolled back).
    async with sessionmaker() as session:
        document = await session.get(Document, document_id)
        if document is not None:
            document.status = "failed"
            document.error_detail = timeout_msg[:2000]
        await session.commit()

    # 2. Bump docs_failed + record the failure in stats (same shape as the normal
    #    failure path), in one atomic UPDATE.
    async with sessionmaker() as session:
        failed_entry = {
            "document_id": str(document_id),
            "stage": "timeout",
            "code": "TIMEOUT",
            "message": timeout_msg[:500],
        }
        stats_expr = _jsonb_array_append("trace_ids", trace_id)
        stats_expr = _jsonb_append(stats_expr, "failed_docs", failed_entry)
        await session.execute(
            update(IngestionRun)
            .where(IngestionRun.id == run_id)
            .values(docs_failed=IngestionRun.docs_failed + 1, stats=stats_expr)
        )
        await session.commit()

    completed = await _try_complete_run(sessionmaker, run_id)
    logger.info(
        "ingestion.document_done",
        run_id=str(run_id),
        document_id=str(document_id),
        status="failed",
        chunks=0,
        events=0,
        timed_out=True,
        run_completed=completed,
        trace_id=trace_id,
    )
    return {
        "document_id": str(document_id),
        "status": "failed",
        "chunk_count": 0,
        "event_count": 0,
        "timed_out": True,
    }


# ---------------------------------------------------------------------------
# Phase-4 follow-up seam.
# ---------------------------------------------------------------------------


async def _enqueue_event_followups(ctx: dict[str, Any], document_id: uuid.UUID) -> None:
    """Enqueue the Phase-4 per-event follow-up jobs after a document's events commit.

    Per §4.1's persist note + §4.0's trigger matrix, for each new event:
      - ``evaluate_alert_rules(event)`` -> ``alert_agent`` for EVERY event (the rules
        themselves decide whether to fire).
      - ``assess_event_impact(event_id)`` -> ``intelligence_agent`` ONLY for qualifying
        events (§4.4: ``event_type`` in :data:`QUALIFYING_EVENT_TYPES` and
        ``confidence`` >= :data:`QUALIFYING_MIN_CONFIDENCE`).

    Best-effort: a failure to read events or enqueue must not fail the document's unit
    of work (the events are already durable; the daily sweep re-enqueues missed ones).
    """
    redis = ctx.get("redis")
    if redis is None:  # e.g. a direct/test invocation without an ARQ pool
        return
    try:
        async with get_sessionmaker()() as session:
            rows = (
                await session.execute(
                    select(Event.id, Event.event_type, Event.confidence).where(
                        Event.document_id == document_id
                    )
                )
            ).all()
        for event_id, event_type, confidence in rows:
            await redis.enqueue_job(
                "evaluate_alert_rules", subject_type="event", subject_id=str(event_id)
            )
            if (
                event_type in QUALIFYING_EVENT_TYPES
                and float(confidence) >= QUALIFYING_MIN_CONFIDENCE
            ):
                await redis.enqueue_job("assess_event_impact", str(event_id))
    except Exception:  # noqa: BLE001 — follow-up enqueue is best-effort
        logger.warning("worker.enqueue_followups_failed", document_id=str(document_id))


# ---------------------------------------------------------------------------
# Helpers — watermark, dedup-insert, run completion, counter plumbing.
# ---------------------------------------------------------------------------


async def _adopt_or_create_run(
    session: AsyncSession, source_id: uuid.UUID, run_id: str | None
) -> uuid.UUID:
    """Adopt the admin-created run row, or create one (create-if-absent).

    Reconciliation of the §7.8.1 run-row-creation boundary (P2.7 review): the
    admin API now creates the ``running`` ``ingestion_runs`` row up front (so it
    can return the id synchronously and enforce the 409 active-run guard
    atomically), then enqueues this fan-out passing that ``run_id``. When
    ``run_id`` is given we ADOPT it — validating it exists and ensuring the
    ``stats.trace_ids`` array the per-doc jobs append to is present (the endpoint
    seeds it, but we also tolerate a row created without it). When ``run_id`` is
    ``None`` (a direct/test invocation, or a future caller) we create the
    ``running`` row here, preserving the original P2.7 behaviour. Either way a
    ``running`` row with id is returned.

    Raises:
        RuntimeError: if a ``run_id`` is supplied but no such row exists (a
            programming error — the endpoint always creates it first).
    """
    if run_id is not None:
        rid = uuid.UUID(run_id)
        run = await session.get(IngestionRun, rid)
        if run is None:
            raise RuntimeError(f"run_source_ingestion: ingestion_run {rid} not found (adopt)")
        # Ensure the trace-id accumulator exists (the endpoint seeds it; be lenient).
        # ``stats`` is NOT NULL (server_default '{}'), so it is always a jsonb object.
        if "trace_ids" not in run.stats:
            await session.execute(
                update(IngestionRun)
                .where(IngestionRun.id == rid)
                .values(
                    stats=func.jsonb_set(
                        IngestionRun.stats, _jsonb_path("trace_ids"), _jsonb([]), True
                    )
                )
            )
        return rid

    run = IngestionRun(source_id=source_id, status="running", stats={"trace_ids": []})
    session.add(run)
    await session.flush()
    return run.id


async def _latest_watermark(session: AsyncSession, source_id: uuid.UUID) -> datetime | None:
    """The incremental ``since`` watermark for a source's next run.

    The ``finished_at`` (or ``started_at`` fallback) of the most recent
    ``status='completed'`` ``ingestion_runs`` row for this source; ``None`` when
    the source has never completed a run (full backfill). Documents are yielded in
    ascending ``published_at``, so a watermark at the last completed run's finish
    time skips everything already ingested.
    """
    run = (
        await session.execute(
            select(IngestionRun)
            .where(IngestionRun.source_id == source_id, IngestionRun.status == "completed")
            .order_by(IngestionRun.started_at.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    if run is None:
        return None
    return run.finished_at or run.started_at


async def _insert_pending_if_new(
    session: AsyncSession, raw: RawDocument, source_id: uuid.UUID
) -> uuid.UUID | None:
    """Insert a ``pending`` ``documents`` row for ``raw`` unless its hash exists.

    Dedupes on ``documents.content_hash`` (the FR-4 skip): returns ``None`` when a
    row with that hash already exists (a skipped duplicate), else inserts a fresh
    ``pending`` row and returns its id. The insert is SAVEPOINT-guarded so a
    concurrent fan-out inserting the same hash trips ``uq_documents_content_hash``
    inside the savepoint only — the outer transaction stays usable and the
    duplicate is recovered as a skip (same safety the P2.6 ``fetch`` node uses).
    """
    content_hash = compute_content_hash(raw.body_markdown)
    existing = (
        await session.execute(select(Document.id).where(Document.content_hash == content_hash))
    ).scalar_one_or_none()
    if existing is not None:
        return None

    document = Document(
        source_id=source_id,
        doc_type=raw.doc_type,
        title=raw.title,
        url=str(raw.url),
        published_at=raw.published_at,
        raw_text=raw.body_markdown,
        content_hash=content_hash,
        language="en",
        status="pending",
        is_synthetic=raw.is_synthetic,
    )
    try:
        async with session.begin_nested():
            session.add(document)
            await session.flush()
    except IntegrityError:
        # A concurrent fan-out won the race; the savepoint rolled back (outer txn
        # intact). Treat as a skipped duplicate.
        logger.info("ingestion.fanout_insert_race_lost", content_hash=content_hash)
        return None
    return document.id


async def _source_id_for_run(session: AsyncSession, run_id: uuid.UUID) -> uuid.UUID:
    """Look up the ``source_id`` of an ``ingestion_runs`` row."""
    source_id = (
        await session.execute(select(IngestionRun.source_id).where(IngestionRun.id == run_id))
    ).scalar_one_or_none()
    if source_id is None:
        raise RuntimeError(f"ingest_document: ingestion_run {run_id} not found")
    return source_id


async def _try_complete_run(
    sessionmaker: async_sessionmaker[AsyncSession], run_id: uuid.UUID
) -> bool:
    """Flip the run to ``completed`` iff all discovered docs have finished.

    Race-safe terminal mark: a single atomic conditional UPDATE sets
    ``status='completed'`` + ``finished_at=now()`` only while the run is still
    open (``finished_at IS NULL``) AND every discovered document has reported in
    (``docs_ingested + docs_failed >= docs_discovered``). Concurrent
    ``ingest_document`` jobs all run this after bumping their counter; the
    ``finished_at IS NULL`` guard means exactly one wins the flip (the one whose
    bump made the run reach its discovered count). Returns ``True`` if THIS call
    performed the flip.

    ``completed`` is terminal even when ``docs_failed > 0`` (§7.8.2: per-document
    failures are visible via the counters/stats, not a separate run state).
    """
    async with sessionmaker() as session:
        result = type_cast(
            "CursorResult[Any]",
            await session.execute(
                update(IngestionRun)
                .where(
                    IngestionRun.id == run_id,
                    IngestionRun.finished_at.is_(None),
                    (IngestionRun.docs_ingested + IngestionRun.docs_failed)
                    >= IngestionRun.docs_discovered,
                )
                .values(status="completed", finished_at=func.now())
            ),
        )
        await session.commit()
    flipped = bool(result.rowcount)
    if flipped:
        logger.info("ingestion.run_completed", run_id=str(run_id))
    return flipped


async def _mark_run_failed(
    sessionmaker: async_sessionmaker[AsyncSession], run_id: uuid.UUID, detail: str
) -> None:
    """Stamp the run ``failed`` with ``detail`` on ``error_detail`` (fan-out abort).

    Terminal failure of the fan-out job itself (§7.8.2): sets ``status='failed'``,
    ``finished_at=now()`` and the cause on ``error_detail`` (truncated). Runs in its
    own committing session so the marker is durable even though the fan-out's own
    transaction has been rolled back.
    """
    async with sessionmaker() as session:
        await session.execute(
            update(IngestionRun)
            .where(IngestionRun.id == run_id)
            .values(status="failed", finished_at=func.now(), error_detail=detail[:2000])
        )
        await session.commit()


# ---------------------------------------------------------------------------
# Phase-4 agent jobs (intelligence / alert / trend / briefing).
# ---------------------------------------------------------------------------

# Daily briefing window: the trailing 24 hours up to the cron tick (§4.3).
_BRIEFING_WINDOW_HOURS = 24


async def assess_event_impact(
    ctx: dict[str, Any], event_id: str, focus: str | None = None
) -> dict[str, Any]:
    """ARQ job: run ``intelligence_agent`` for one qualifying event (§4.4).

    Idempotent (an existing insight short-circuits to a no-op); the caller's commit
    makes the insight + citations durable as a unit. ``focus`` is the optional
    ``POST /api/v1/insights`` steer (§7.6.5), threaded into the assessment prompt.
    """
    provider = ctx["provider"]
    async with get_sessionmaker()() as session:
        result = await run_intelligence(provider, session, event_id=event_id, focus=focus)
        await session.commit()
    return result


async def assess_trend_impact(
    ctx: dict[str, Any], trend_id: str, focus: str | None = None
) -> dict[str, Any]:
    """ARQ job: run ``intelligence_agent`` for one trend (§7.6.5 trendId path).

    Idempotent (an existing trend insight short-circuits). ``focus`` is the optional
    ``POST /api/v1/insights`` steer, threaded into the assessment prompt.
    """
    provider = ctx["provider"]
    async with get_sessionmaker()() as session:
        result = await run_trend_intelligence(provider, session, trend_id=trend_id, focus=focus)
        await session.commit()
    return result


async def evaluate_alert_rules(
    ctx: dict[str, Any], subject_type: str, subject_id: str
) -> dict[str, Any]:
    """ARQ job: run ``alert_agent`` for one event or trend subject (§4.6)."""
    provider = ctx["provider"]
    async with get_sessionmaker()() as session:
        result = await run_alert_evaluation(
            provider, session, subject_type=subject_type, subject_id=subject_id
        )
        await session.commit()
    return result


async def detect_trends(ctx: dict[str, Any]) -> dict[str, Any]:
    """ARQ cron job (hourly): run ``trend_agent`` and alert-evaluate new trends (§4.5)."""
    provider = ctx["provider"]
    async with get_sessionmaker()() as session:
        result = await run_trend_detection(provider, session)
        await session.commit()
    redis = ctx.get("redis")
    if redis is not None:
        for trend_id in result.get("stored_trend_ids", []):
            await redis.enqueue_job(
                "evaluate_alert_rules", subject_type="trend", subject_id=str(trend_id)
            )
    record_cron_success("detect_trends")
    return {
        "stored": len(result.get("stored_trend_ids", [])),
        "detections": result.get("detections", 0),
    }


async def compose_daily_briefing(
    ctx: dict[str, Any], window_start: str | None = None, window_end: str | None = None
) -> dict[str, Any]:
    """ARQ cron job (06:00 UTC): compose the persona briefings over the window (§4.3).

    Defaults to the trailing ``_BRIEFING_WINDOW_HOURS`` ending now; an explicit
    ``window_start`` / ``window_end`` (ISO-8601) drives on-demand backfill.
    """
    provider = ctx["provider"]
    end = datetime.fromisoformat(window_end) if window_end else datetime.now(UTC)
    start = (
        datetime.fromisoformat(window_start)
        if window_start
        else end - timedelta(hours=_BRIEFING_WINDOW_HOURS)
    )
    async with get_sessionmaker()() as session:
        result = await run_briefing(provider, session, window_start=start, window_end=end)
        await session.commit()
    record_cron_success("compose_daily_briefing")
    return result


# ---------------------------------------------------------------------------
# WorkerSettings — the single ARQ entry point.
# ---------------------------------------------------------------------------


class WorkerSettings:
    """ARQ worker configuration consumed by ``arq app.worker.WorkerSettings``.

    Registers the two ingestion jobs and wires the engine/provider lifecycle. The
    Phase-4 cron jobs (``compose_daily_briefing`` 06:00 UTC, ``detect_trends``
    hourly, ``sweep_stalled_work``, ``prune_orphaned_checkpoints``) and the
    on-demand P4 jobs (``assess_event_impact`` / ``evaluate_alert_rules``) are NOT
    registered here yet — see ``TODO(P4)`` below and the seam in
    ``_enqueue_event_followups``.
    """

    # ``ingest_document`` is registered via ``arq.worker.func`` so it carries its
    # own GENEROUS per-function ``timeout`` (the hard backstop) independent of the
    # global ``job_timeout`` (which stays sized for the cheap fan-out). The internal
    # soft budget inside ``ingest_document`` (SOFT_DOC_BUDGET_SECONDS) self-heals a
    # slow doc well before this hard cap is reached — see CRITICAL C1.
    functions = [
        run_source_ingestion,
        arq_func(ingest_document, timeout=_INGEST_DOC_HARD_TIMEOUT_SECONDS),
        # Phase-4 agent jobs (auto-triggered by ingestion + the admin trigger + cron).
        assess_event_impact,
        assess_trend_impact,
        evaluate_alert_rules,
        detect_trends,
        compose_daily_briefing,
    ]
    # §4.3/§4.5 cron: trends hourly (minute 15), briefings daily at 06:00 UTC. The
    # sweep_stalled_work / prune_orphaned_checkpoints crons are Phase-6.
    cron_jobs = [
        cron(detect_trends, minute=15),
        cron(compose_daily_briefing, hour=6, minute=0),
    ]

    redis_settings = RedisSettings.from_dsn(get_settings().redis_url or "redis://localhost:6379")
    on_startup = on_startup
    on_shutdown = on_shutdown
    on_job_start = on_job_start
    max_jobs = _MAX_JOBS
    job_timeout = _JOB_TIMEOUT_SECONDS
    keep_result = _KEEP_RESULT_SECONDS


__all__ = [
    "SOFT_DOC_BUDGET_SECONDS",
    "WorkerSettings",
    "run_source_ingestion",
    "ingest_document",
    "on_startup",
    "on_shutdown",
]
