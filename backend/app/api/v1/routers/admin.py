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
from datetime import datetime

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from app.api.deps import ArqPool, DbSession, require_roles
from app.core.errors import DUPLICATE_RESOURCE, RUN_NOT_FOUND, ApiError
from app.core.pagination import CursorPage, clamp_limit, decode_cursor, encode_cursor
from app.models.ingestion_run import IngestionRun
from app.models.llm_call import LLMCall
from app.models.source import Source
from app.models.user import User
from app.schemas.admin import (
    IngestionRunAcceptedResponse,
    IngestionRunResponse,
    IngestionRunTriggerRequest,
)

router = APIRouter()

# Only "mock" is wired for the MVP; this is the seed row's source_key (§5.9 seed).
_MOCK_SOURCE_KEY = "mock"

# The admin who triggers a run is the dependency-injected admin user (below).
RequireAdmin = Depends(require_roles("admin"))


async def _mock_source(session: DbSession) -> Source:
    """Resolve the seeded Mock Fixture Feed source (``source_key='mock'``).

    Raises 500-shaped ``ApiError`` only via the generic handler if absent; the
    source is migration/seed-guaranteed, so a clear lookup keeps the endpoint
    self-describing.
    """
    source = await session.scalar(select(Source).where(Source.source_key == _MOCK_SOURCE_KEY))
    if source is None:
        raise ApiError(
            RUN_NOT_FOUND,
            "The mock ingestion source is not provisioned.",
            status=500,
        )
    return source


async def _cost_usd_for_trace_ids(session: DbSession, trace_ids: list[str]) -> float:
    """Live ``costUsd`` for a run: ``sum(cost_usd) WHERE trace_id = ANY(trace_ids)``.

    §7.8.2: ``costUsd`` is computed live from ``llm_calls`` keyed by the run's
    ``stats.trace_ids`` (a uuid[]). No prefix matching — ``llm_calls.trace_id`` is
    a uuid column. Returns ``0.0`` when the run has no trace ids yet (a brand-new
    run) or no matching calls. The ``Numeric`` sum is coerced to ``float`` for the
    camelCase JSON.
    """
    if not trace_ids:
        return 0.0
    # Only well-formed uuids are valid trace ids; ignore any malformed entry so a
    # corrupt stats array cannot 500 the read.
    parsed: list[uuid.UUID] = []
    for value in trace_ids:
        try:
            parsed.append(uuid.UUID(str(value)))
        except (ValueError, TypeError):
            continue
    if not parsed:
        return 0.0
    total = await session.scalar(
        select(func.coalesce(func.sum(LLMCall.cost_usd), 0)).where(LLMCall.trace_id.in_(parsed))
    )
    return float(total or 0)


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
    await arq_pool.enqueue_job(
        "run_source_ingestion",
        str(source.id),
        str(run_id),
        body.limit,
        body.since.isoformat() if body.since is not None else None,
    )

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
    limit: int | None = Query(default=None, ge=1, le=100),
    _admin: User = RequireAdmin,
) -> CursorPage[IngestionRunResponse]:
    """Cursor-paginated ingestion-run history, newest first (§7.8.2, §7.1.1).

    Sorted ``(started_at DESC, id DESC)``; the keyset cursor is
    ``[started_at_iso, id_str]``. Each item carries the run columns + the verbatim
    ``stats`` subset + a live-computed ``costUsd`` (from ``llm_calls`` by the run's
    ``stats.trace_ids``).
    """
    page_size = clamp_limit(limit)

    stmt = (
        select(IngestionRun, Source.source_key)
        .join(Source, Source.id == IngestionRun.source_id)
        .order_by(IngestionRun.started_at.desc(), IngestionRun.id.desc())
        .limit(page_size + 1)  # fetch one extra to detect hasMore
    )
    if cursor is not None:
        keyset = decode_cursor(cursor)
        # Keyset is [started_at_iso, id_str]; resume strictly after it.
        last_started = datetime.fromisoformat(keyset[0])
        last_id = uuid.UUID(keyset[1])
        stmt = stmt.where(
            (IngestionRun.started_at < last_started)
            | ((IngestionRun.started_at == last_started) & (IngestionRun.id < last_id))
        )

    rows = (await session.execute(stmt)).all()
    has_more = len(rows) > page_size
    rows = rows[:page_size]

    items: list[IngestionRunResponse] = []
    for run, source_key in rows:
        trace_ids = (run.stats or {}).get("trace_ids", [])
        cost = await _cost_usd_for_trace_ids(session, trace_ids)
        items.append(_run_to_response(run, source_key, cost))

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
    trace_ids = (run.stats or {}).get("trace_ids", [])
    cost = await _cost_usd_for_trace_ids(session, trace_ids)
    return _run_to_response(run, source_key, cost)


__all__: list[str] = ["router"]
