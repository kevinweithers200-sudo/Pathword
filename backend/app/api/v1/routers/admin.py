"""Admin router: ingestion trigger + run history (§7.8.1, §7.8.2).

The admin lever for the MVP ingestion path. ``POST /admin/ingestion/runs`` kicks
off a MockSourceConnector run through the ARQ worker; ``GET /admin/ingestion/runs``
(+ ``/{id}``) is the pollable run-status surface the frontend admin view reads.

Run-row-creation boundary (reconciled with the P2.7 worker — §7.8.1)
--------------------------------------------------------------------
The ENDPOINT creates the ``ingestion_runs`` row (``status='running'``) so it can
(a) return the ``runId`` synchronously in the 202 and (b) enforce the 409
active-run guard **atomically**, THEN enqueues the worker fan-out passing that
``run_id``. ``app.worker.run_source_ingestion`` adopts the row rather than
creating a second one (create-if-absent keeps the direct/test path working).

409 active-run guard (race-safe — §7.8.1)
-----------------------------------------
Re-triggering while a run is already ``running`` for the source returns
``409 DUPLICATE_RESOURCE`` with ``details.activeRunId``. The guard is race-safe at
TWO layers: a friendly pre-check SELECTs an existing ``running`` row (the common
path), AND the INSERT is protected by the partial unique index
``uq_ingestion_runs_one_running_per_source`` (migration 0005) so a concurrent
second trigger that slips past the SELECT trips an ``IntegrityError``, which is
caught and converted to the same 409 (with the now-visible active run's id). No
SELECT ... FOR UPDATE is needed: the unique index is the authority.

All routes are admin-only (``require_roles("admin")``) — analyst/pm/exec get 403,
unauthenticated gets 401, both via the §7.1.2 envelope.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from app.api.deps import ArqPool, DbSession, require_roles
from app.core.errors import (
    DUPLICATE_RESOURCE,
    ENQUEUE_FAILED,
    INTERNAL_ERROR,
    RUN_NOT_FOUND,
    ApiError,
)
from app.core.pagination import CursorPage, clamp_limit, decode_keyset, encode_cursor
from app.models.audit_log import AuditLog
from app.models.ingestion_run import IngestionRun
from app.models.llm_call import LLMCall
from app.models.source import Source
from app.models.user import User
from app.schemas.admin import (
    AgentUsage,
    DayUsage,
    IngestionRunAcceptedResponse,
    IngestionRunResponse,
    IngestionRunTriggerRequest,
    JobTriggeredResponse,
    LlmUsageResponse,
    ModelUsage,
    UsageTotals,
)
from app.schemas.reads import AuditLogItem
from app.services.audit_service import record_audit
from app.services.cost_service import compute_llm_usage

router = APIRouter()

# Only "mock" is wired for the MVP; this is the seed row's source_key (§5.9 seed).
_MOCK_SOURCE_KEY = "mock"

# §7.8.3 friendly job name → the ARQ cron function registered in app.worker.
_JOB_NAME_TO_ARQ = {
    "run_briefing": "compose_daily_briefing",
    "run_trend_detection": "detect_trends",
}

# §7.1.2 registry code for an unknown {jobName} on the admin job trigger.
JOB_NOT_FOUND = "JOB_NOT_FOUND"

# The admin who triggers a run is the dependency-injected admin user (below).
RequireAdmin = Depends(require_roles("admin"))


async def _mock_source(session: DbSession) -> Source:
    """Resolve the seeded Mock Fixture Feed source (``source_key='mock'``).

    The source is migration/seed-guaranteed, so its absence is a server-side
    misconfiguration, not a client error: raise 500 ``INTERNAL_ERROR`` (not the
    404-coded ``RUN_NOT_FOUND``, which would mislabel a provisioning gap as a
    missing run). A clear lookup keeps the endpoint self-describing.
    """
    source = await session.scalar(select(Source).where(Source.source_key == _MOCK_SOURCE_KEY))
    if source is None:
        raise ApiError(
            INTERNAL_ERROR,
            "The mock ingestion source is not provisioned.",
            status=500,
        )
    return source


def _parse_trace_ids(trace_ids: list[Any]) -> list[uuid.UUID]:
    """Parse a run's ``stats.trace_ids`` into uuids, dropping malformed entries.

    Only well-formed uuids are valid trace ids; a corrupt stats array must not be
    able to 500 the read, so any non-uuid entry is silently skipped.
    """
    parsed: list[uuid.UUID] = []
    for value in trace_ids:
        try:
            parsed.append(uuid.UUID(str(value)))
        except (ValueError, TypeError):
            continue
    return parsed


async def _costs_for_runs(session: DbSession, runs: list[IngestionRun]) -> dict[uuid.UUID, float]:
    """Live ``costUsd`` for a *page* of runs in ONE query (avoids the N+1).

    §7.8.2: each run's ``costUsd`` is ``sum(cost_usd) FROM llm_calls WHERE
    trace_id = ANY(run.stats.trace_ids)``. Computing that per-run means up to
    ``len(page)`` serial subqueries (an application-level N+1). Instead we:

    1. Collect EVERY trace id across the whole page (deduped) and run a single
       ``SELECT trace_id, sum(cost_usd) ... WHERE trace_id = ANY(:all) GROUP BY
       trace_id`` — one round-trip regardless of page size.
    2. Re-sum per run in Python by intersecting each run's own trace ids with that
       ``{trace_id: cost}`` map. (A trace id can in principle appear on >1 run, so
       we sum per run rather than partition — exact ``costUsd`` is preserved.)

    *** Pattern note for P3+ list endpoints: do NOT clone the per-row subquery —
        batch the keyed aggregate across the page exactly like this. ***

    Returns a ``{run_id: cost_usd}`` map (every run present; ``0.0`` when a run has
    no trace ids or no matching calls). The ``Numeric`` sum is coerced to ``float``
    for the camelCase JSON.
    """
    per_run_trace_ids: dict[uuid.UUID, list[uuid.UUID]] = {
        run.id: _parse_trace_ids((run.stats or {}).get("trace_ids", [])) for run in runs
    }
    all_trace_ids = {tid for tids in per_run_trace_ids.values() for tid in tids}
    if not all_trace_ids:
        return {run.id: 0.0 for run in runs}

    rows = (
        await session.execute(
            select(LLMCall.trace_id, func.sum(LLMCall.cost_usd))
            .where(LLMCall.trace_id.in_(all_trace_ids))
            .group_by(LLMCall.trace_id)
        )
    ).all()
    cost_by_trace: dict[uuid.UUID, float] = {tid: float(total or 0) for tid, total in rows}

    return {
        run_id: sum(cost_by_trace.get(tid, 0.0) for tid in tids)
        for run_id, tids in per_run_trace_ids.items()
    }


def _run_to_response(run: IngestionRun, connector: str, cost_usd: float) -> IngestionRunResponse:
    """Shape one run row into the §7.8.2 response (stats passed through verbatim)."""
    return IngestionRunResponse(
        id=run.id,
        connector=connector,
        status=run.status,
        started_at=run.started_at,
        finished_at=run.finished_at,
        docs_discovered=run.docs_discovered,
        docs_ingested=run.docs_ingested,
        docs_failed=run.docs_failed,
        error_detail=run.error_detail,
        stats=run.stats or {},
        cost_usd=cost_usd,
        created_at=run.created_at,
        updated_at=run.updated_at,
    )


@router.post(
    "/ingestion/runs",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=IngestionRunAcceptedResponse,
    summary="Trigger a mock ingestion run (admin)",
)
async def trigger_ingestion_run(
    body: IngestionRunTriggerRequest,
    response: Response,
    session: DbSession,
    arq_pool: ArqPool,
    admin: User = RequireAdmin,
) -> IngestionRunAcceptedResponse:
    """Kick off a MockSourceConnector ingestion run (§7.8.1).

    Creates the ``running`` ``ingestion_runs`` row (enforcing the 409 active-run
    guard), enqueues ``run_source_ingestion(source_id, run_id, limit, since)`` on
    the ARQ pool, and returns ``202`` with the freshly created run. A second
    trigger while a run is ``running`` returns ``409 DUPLICATE_RESOURCE`` with
    ``details.activeRunId``.
    """
    source = await _mock_source(session)

    # Friendly pre-check: surface the active run's id directly (the common path).
    active = await session.scalar(
        select(IngestionRun).where(
            IngestionRun.source_id == source.id,
            IngestionRun.status == "running",
        )
    )
    if active is not None:
        raise ApiError(
            DUPLICATE_RESOURCE,
            "An ingestion run is already in progress for this source.",
            status=409,
            details={"activeRunId": str(active.id)},
        )

    # Create the running row. The partial unique index makes this the authoritative
    # guard: a concurrent trigger that passed the SELECT above trips IntegrityError.
    run = IngestionRun(source_id=source.id, status="running", stats={"trace_ids": []})
    session.add(run)
    try:
        await session.flush()
    except IntegrityError as exc:
        await session.rollback()
        # Lost the race to a concurrent trigger; re-read the winning active run so
        # the 409 still carries a real activeRunId (§7.8.1).
        winner = await session.scalar(
            select(IngestionRun).where(
                IngestionRun.source_id == source.id,
                IngestionRun.status == "running",
            )
        )
        raise ApiError(
            DUPLICATE_RESOURCE,
            "An ingestion run is already in progress for this source.",
            status=409,
            details={"activeRunId": str(winner.id) if winner is not None else None},
        ) from exc

    run_id = run.id
    created_at = run.created_at
    docs_discovered = run.docs_discovered
    await session.commit()

    # Enqueue the worker fan-out, passing the run_id so the worker ADOPTS this row
    # (reconciled run-row boundary). ``since`` is serialized to ISO-8601 for the
    # arq payload; the worker parses it back. ``limit`` passes through (None or int).
    #
    # COMPENSATION (§7.8.1): the running row is already committed (so the 202 can
    # carry runId and the partial-unique guard is held). If the enqueue fails AFTER
    # that commit (redis blip / pool down), the row would be durably ``running``
    # with no worker job — and since there is no P4 sweeper yet, the partial unique
    # index would 409 EVERY future trigger forever. So on enqueue failure we stamp
    # this just-created run ``failed`` (preserving the audit trail) and COMMIT that,
    # which releases the active-run guard so the next POST can cleanly retry, then
    # surface 503 ENQUEUE_FAILED for the client to retry.
    try:
        await arq_pool.enqueue_job(
            "run_source_ingestion",
            str(source.id),
            str(run_id),
            body.limit,
            body.since.isoformat() if body.since is not None else None,
        )
    except Exception as exc:
        run.status = "failed"
        run.finished_at = func.now()
        run.error_detail = f"failed to enqueue ingestion job: {exc}"[:2000]
        await session.commit()
        raise ApiError(
            ENQUEUE_FAILED,
            "Could not enqueue the ingestion job; please retry.",
            status=503,
        ) from exc

    # §13.4: audit the successful trigger (the running row is already committed; this
    # records who triggered it, with the connector + run parameters in ``detail``).
    record_audit(
        session,
        action="ingestion.trigger",
        resource_type="ingestion_run",
        user_id=admin.id,
        resource_id=run_id,
        detail={
            "connector": source.source_key,
            "limit": body.limit,
            "since": body.since.isoformat() if body.since is not None else None,
        },
    )
    await session.commit()

    response.headers["Location"] = f"/api/v1/admin/ingestion/runs/{run_id}"
    return IngestionRunAcceptedResponse(
        id=run_id,
        connector=source.source_key,
        status="running",
        requested_by=admin.id,
        docs_discovered=docs_discovered,
        created_at=created_at,
    )


@router.get(
    "/ingestion/runs",
    response_model=CursorPage[IngestionRunResponse],
    summary="List ingestion runs, newest first (admin)",
)
async def list_ingestion_runs(
    session: DbSession,
    cursor: str | None = Query(default=None),
    # No numeric bounds here: ``clamp_limit`` (the pagination helper) is the single
    # source of truth for page-size bounds [1, MAX_LIMIT], so an out-of-range limit
    # is clamped, not rejected with a 422 (§7.1). Don't duplicate ``le=MAX_LIMIT``.
    limit: int | None = Query(default=None),
    _admin: User = RequireAdmin,
) -> CursorPage[IngestionRunResponse]:
    """Cursor-paginated ingestion-run history, newest first (§7.8.2, §7.1.1).

    Sorted ``(started_at DESC, id DESC)``; the keyset cursor is
    ``[started_at_iso, id_str]``. Each item carries the run columns + the verbatim
    ``stats`` subset + a live-computed ``costUsd`` (from ``llm_calls`` by the run's
    ``stats.trace_ids``, batched across the page in one query — see
    :func:`_costs_for_runs`).
    """
    page_size = clamp_limit(limit)

    stmt = (
        select(IngestionRun, Source.source_key)
        .join(Source, Source.id == IngestionRun.source_id)
        .order_by(IngestionRun.started_at.desc(), IngestionRun.id.desc())
        .limit(page_size + 1)  # fetch one extra to detect hasMore
    )
    if cursor is not None:
        # decode_keyset validates the (timestamp, uuid) shape behind INVALID_CURSOR,
        # so a tampered/wrong-shape cursor is a clean 400 — never a 500 here.
        last_started, last_id = decode_keyset(cursor)
        # Resume strictly after the keyset (DESC ordering).
        stmt = stmt.where(
            (IngestionRun.started_at < last_started)
            | ((IngestionRun.started_at == last_started) & (IngestionRun.id < last_id))
        )

    rows = (await session.execute(stmt)).all()
    has_more = len(rows) > page_size
    rows = rows[:page_size]

    page_runs = [run for run, _ in rows]
    costs = await _costs_for_runs(session, page_runs)
    items = [_run_to_response(run, source_key, costs[run.id]) for run, source_key in rows]

    next_cursor: str | None = None
    if has_more and items:
        last_run = rows[-1][0]
        next_cursor = encode_cursor([last_run.started_at.isoformat(), str(last_run.id)])

    return CursorPage[IngestionRunResponse](items=items, next_cursor=next_cursor, has_more=has_more)


@router.get(
    "/ingestion/runs/{run_id}",
    response_model=IngestionRunResponse,
    summary="Get one ingestion run's detailed status (admin)",
)
async def get_ingestion_run(
    run_id: uuid.UUID,
    session: DbSession,
    _admin: User = RequireAdmin,
) -> IngestionRunResponse:
    """Single run's detailed per-stage status (§7.8.2).

    Top-level fields map 1:1 onto the ``ingestion_runs`` columns; ``stats`` is the
    jsonb verbatim (per-stage progress lives under ``stats.stage_counts`` when the
    worker writes it); ``costUsd`` is the live ``llm_calls`` sum by trace ids.
    Unknown id → ``404 RUN_NOT_FOUND``.
    """
    row = (
        await session.execute(
            select(IngestionRun, Source.source_key)
            .join(Source, Source.id == IngestionRun.source_id)
            .where(IngestionRun.id == run_id)
        )
    ).first()
    if row is None:
        raise ApiError(
            RUN_NOT_FOUND,
            f"No ingestion run exists with id {run_id}.",
            status=404,
            details={"runId": str(run_id)},
        )
    run, source_key = row
    costs = await _costs_for_runs(session, [run])
    return _run_to_response(run, source_key, costs[run.id])


@router.post(
    "/jobs/{job_name}",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=JobTriggeredResponse,
    summary="Trigger a scheduled job on demand (admin)",
)
async def trigger_job(
    job_name: str,
    session: DbSession,
    arq_pool: ArqPool,
    admin: User = RequireAdmin,
) -> JobTriggeredResponse:
    """Enqueue one of the registered cron jobs on demand (§7.8.3).

    ``job_name`` ∈ ``{run_briefing, run_trend_detection}`` maps to the ARQ cron
    function in ``app.worker``. Every trigger writes an ``audit_log`` row
    (``admin.job.triggered``). Unknown name → ``404 JOB_NOT_FOUND`` with
    ``details.knownJobs``; a queue outage → ``503 ENQUEUE_FAILED``.
    """
    arq_func = _JOB_NAME_TO_ARQ.get(job_name)
    if arq_func is None:
        raise ApiError(
            JOB_NOT_FOUND,
            f"Unknown job '{job_name}'.",
            status=404,
            details={"knownJobs": sorted(_JOB_NAME_TO_ARQ)},
        )

    try:
        job = await arq_pool.enqueue_job(arq_func)
    except Exception as exc:
        raise ApiError(
            ENQUEUE_FAILED,
            "Could not enqueue the job; please retry.",
            status=503,
        ) from exc
    if job is None:
        # enqueue_job only returns None when a job with the same explicit id is
        # already queued; we pass no id, so this is an unexpected queue fault.
        raise ApiError(ENQUEUE_FAILED, "Could not enqueue the job; please retry.", status=503)

    session.add(
        AuditLog(
            user_id=admin.id,
            action="admin.job.triggered",
            resource_type="admin_job",
            detail={"job_name": job_name},
        )
    )
    await session.commit()

    return JobTriggeredResponse(
        job_id=f"arq:{job.job_id}",
        job_name=job_name,
        enqueued_at=datetime.now(UTC),
    )


@router.get(
    "/llm-usage",
    response_model=LlmUsageResponse,
    summary="LLM cost & usage aggregates (admin)",
)
async def llm_usage(
    session: DbSession,
    from_: Annotated[datetime | None, Query(alias="from")] = None,
    to: Annotated[datetime | None, Query(alias="to")] = None,
    _admin: User = RequireAdmin,
) -> LlmUsageResponse:
    """Cost & usage rollups over ``llm_calls`` (§7.8.4 / FR-34).

    ``from``/``to`` default to the trailing 30 days. Returns window totals plus
    GROUP BY rollups by agent, by model, and by day (agent/model ordered by
    spend desc; days ascending). No pagination — the aggregate is small.
    """
    to_dt = to or datetime.now(UTC)
    from_dt = from_ or (to_dt - timedelta(days=30))
    rollup = await compute_llm_usage(session, from_dt, to_dt)
    t = rollup.totals
    return LlmUsageResponse(
        from_=from_dt,
        to=to_dt,
        totals=UsageTotals(
            calls=t.calls,
            prompt_tokens=t.prompt_tokens,
            completion_tokens=t.completion_tokens,
            cost_usd=t.cost_usd,
        ),
        by_agent=[
            AgentUsage(
                agent=b.key,
                calls=b.calls,
                prompt_tokens=b.prompt_tokens,
                completion_tokens=b.completion_tokens,
                cost_usd=b.cost_usd,
            )
            for b in rollup.by_agent
        ],
        by_model=[
            ModelUsage(
                model=b.key,
                calls=b.calls,
                prompt_tokens=b.prompt_tokens,
                completion_tokens=b.completion_tokens,
                cost_usd=b.cost_usd,
            )
            for b in rollup.by_model
        ],
        by_day=[
            DayUsage(
                day=b.key,
                calls=b.calls,
                prompt_tokens=b.prompt_tokens,
                completion_tokens=b.completion_tokens,
                cost_usd=b.cost_usd,
            )
            for b in rollup.by_day
        ],
    )


def _audit_to_response(entry: AuditLog) -> AuditLogItem:
    """Shape one ``audit_log`` row into the §7.8.5 response (detail passed verbatim)."""
    return AuditLogItem(
        id=entry.id,
        user_id=entry.user_id,
        action=entry.action,
        resource_type=entry.resource_type,
        resource_id=entry.resource_id,
        detail=entry.detail or {},
        created_at=entry.created_at,
    )


@router.get(
    "/audit-log",
    response_model=CursorPage[AuditLogItem],
    summary="Query the append-only audit log (admin)",
)
async def list_audit_log(
    session: DbSession,
    user_id: Annotated[uuid.UUID | None, Query(alias="userId")] = None,
    action: Annotated[str | None, Query()] = None,
    resource_type: Annotated[str | None, Query(alias="resourceType")] = None,
    from_: Annotated[datetime | None, Query(alias="from")] = None,
    to: Annotated[datetime | None, Query()] = None,
    cursor: Annotated[str | None, Query()] = None,
    limit: Annotated[int | None, Query()] = None,
    _admin: User = RequireAdmin,
) -> CursorPage[AuditLogItem]:
    """Admin-only window onto the append-only ``audit_log`` table (§7.8.5, §13.4).

    Cursor-paginated, sorted ``(created_at DESC, id DESC)``; filters: ``userId``,
    ``action`` (exact dotted-name match), ``resourceType``, and ``from``/``to`` on
    ``created_at``. Read-only by construction — the table rejects UPDATE/DELETE at
    the DB level (migration 0002), so there is no mutation route.
    """
    page = clamp_limit(limit)
    stmt = select(AuditLog).order_by(AuditLog.created_at.desc(), AuditLog.id.desc()).limit(page + 1)
    if user_id is not None:
        stmt = stmt.where(AuditLog.user_id == user_id)
    if action is not None:
        stmt = stmt.where(AuditLog.action == action)
    if resource_type is not None:
        stmt = stmt.where(AuditLog.resource_type == resource_type)
    if from_ is not None:
        stmt = stmt.where(AuditLog.created_at >= from_)
    if to is not None:
        stmt = stmt.where(AuditLog.created_at <= to)
    if cursor is not None:
        last_created, last_id = decode_keyset(cursor)
        stmt = stmt.where(
            (AuditLog.created_at < last_created)
            | ((AuditLog.created_at == last_created) & (AuditLog.id < last_id))
        )

    rows = list((await session.execute(stmt)).scalars().all())
    has_more = len(rows) > page
    rows = rows[:page]
    next_cursor = (
        encode_cursor([rows[-1].created_at.isoformat(), str(rows[-1].id)])
        if has_more and rows
        else None
    )
    return CursorPage[AuditLogItem](
        items=[_audit_to_response(r) for r in rows], next_cursor=next_cursor, has_more=has_more
    )


__all__: list[str] = ["router"]
