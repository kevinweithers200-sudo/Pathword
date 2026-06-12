"""``/api/v1/insights`` — list + on-demand impact-assessment request (§7.6.5 / §4.4)."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Query, status
from pydantic import Field
from sqlalchemy import select

from app.api.deps import ArqPool, CurrentUser, DbSession
from app.core.errors import DUPLICATE_RESOURCE, ENQUEUE_FAILED, VALIDATION_ERROR, ApiError
from app.core.pagination import CursorPage, clamp_limit, decode_keyset, encode_cursor
from app.models.event import Event
from app.models.insight import Insight
from app.schemas.common import ApiModel
from app.schemas.reads import InsightResponse
from app.services.audit_service import record_audit

router = APIRouter()

# §7.1.2 registry code for an unknown eventId on the on-demand assessment request.
EVENT_NOT_FOUND = "EVENT_NOT_FOUND"

# §7.6.5 in-flight guard: a Redis key per target (TTL 10 min) dedupes concurrent
# assessment requests for the same event; the TTL is also the release.
_INSIGHT_INFLIGHT_TTL_SECONDS = 600


class InsightRequest(ApiModel):
    """``POST /api/v1/insights`` body (§7.6.5): exactly one of eventId/trendId, + focus."""

    event_id: uuid.UUID | None = None
    trend_id: uuid.UUID | None = None
    focus: str | None = Field(default=None, max_length=500)


class InsightRequestAccepted(ApiModel):
    """``POST /api/v1/insights`` 202 body (§7.6.5)."""

    job_id: str
    status: str = "queued"
    event_id: uuid.UUID


def _to_response(i: Insight) -> InsightResponse:
    return InsightResponse(
        id=i.id,
        insight_type=i.insight_type,
        title=i.title,
        body_markdown=i.body_markdown,
        impact_level=i.impact_level,
        confidence=float(i.confidence),
        competitor_id=i.competitor_id,
        event_id=i.event_id,
        trend_id=i.trend_id,
        payload=i.payload,
        created_by_agent=i.created_by_agent,
        created_at=i.created_at,
    )


@router.get("", response_model=CursorPage[InsightResponse], summary="List insights, newest first")
async def list_insights(
    session: DbSession,
    _user: CurrentUser,
    cursor: str | None = Query(default=None),
    limit: int | None = Query(default=None),
    event_id: str | None = Query(default=None, alias="eventId"),
    competitor_id: str | None = Query(default=None, alias="competitorId"),
) -> CursorPage[InsightResponse]:
    """Cursor-paginated insights, ``(created_at DESC, id DESC)`` (§7.1.1)."""
    page = clamp_limit(limit)
    stmt = select(Insight).order_by(Insight.created_at.desc(), Insight.id.desc()).limit(page + 1)
    if event_id is not None:
        stmt = stmt.where(Insight.event_id == event_id)
    if competitor_id is not None:
        stmt = stmt.where(Insight.competitor_id == competitor_id)
    if cursor is not None:
        lt, li = decode_keyset(cursor)
        stmt = stmt.where(
            (Insight.created_at < lt) | ((Insight.created_at == lt) & (Insight.id < li))
        )
    rows = list((await session.execute(stmt)).scalars().all())
    has_more = len(rows) > page
    rows = rows[:page]
    next_cursor = (
        encode_cursor([rows[-1].created_at.isoformat(), str(rows[-1].id)])
        if has_more and rows
        else None
    )
    return CursorPage[InsightResponse](
        items=[_to_response(r) for r in rows], next_cursor=next_cursor, has_more=has_more
    )


def _decode_redis_value(raw: object) -> str | None:
    """Normalise a Redis GET result (bytes | str | None) to a plain string."""
    if raw is None:
        return None
    return raw.decode() if isinstance(raw, bytes) else str(raw)


@router.post(
    "",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=InsightRequestAccepted,
    summary="Request an on-demand impact assessment (any role)",
)
async def request_insight(
    body: InsightRequest,
    session: DbSession,
    arq_pool: ArqPool,
    user: CurrentUser,
) -> InsightRequestAccepted:
    """Request an on-demand strategic impact assessment for an event (§7.6.5).

    Any authenticated role may request one. Exactly one of ``eventId`` / ``trendId``
    is required (both or neither → ``400 VALIDATION_ERROR``); an unknown ``eventId``
    → ``404 EVENT_NOT_FOUND``. The request enqueues the existing ``assess_event_impact``
    ARQ job (the same job the ingestion pipeline auto-fires); the client polls
    ``GET /insights?eventId=…`` until the new immutable row appears (insights have no
    placeholder state, so none is created). A request while a job for the same event
    is in flight → ``409 DUPLICATE_RESOURCE`` (``details.activeJobId``), deduped by a
    per-target Redis key (``insight:inflight:<eventId>``, TTL 10 min). Writes an
    ``insight.request`` audit row (FR-35) in the same transaction.

    ``focus`` is threaded into the assessment (it steers the assess_impact prompt, §7.6.5).

    Reconciliation (§7.6.5 — bundled plan amendment): the ``intelligence_agent``
    assesses **events only** (it loads an event, retrieves event-anchored context, and
    stores an insight keyed by ``event_id``), so a ``trendId`` request returns
    ``400 VALIDATION_ERROR`` (not yet supported). A true trend-assessment path is a
    substantial parallel agent that cannot be exercised while the corpus produces no
    trends (#36), so it is a tracked follow-up; the event path (with ``focus``) is the
    demoed capability (§2 US-A2).
    """
    if (body.event_id is None) == (body.trend_id is None):
        raise ApiError(
            VALIDATION_ERROR,
            "Provide exactly one of eventId or trendId.",
            status=400,
        )
    if body.trend_id is not None:
        # Reconciled gap: no trend-assessment path exists in the intelligence_agent yet.
        raise ApiError(
            VALIDATION_ERROR,
            "Trend-based assessment is not yet supported; provide eventId.",
            status=400,
            details={"unsupported": "trendId"},
        )

    event_id = body.event_id
    assert event_id is not None  # narrowed by the exactly-one check above (for mypy)
    exists = await session.scalar(select(Event.id).where(Event.id == event_id))
    if exists is None:
        raise ApiError(
            EVENT_NOT_FOUND,
            f"No event exists with id {event_id}.",
            status=404,
            details={"eventId": str(event_id)},
        )

    inflight_key = f"insight:inflight:{event_id}"
    claimed = await arq_pool.set(inflight_key, "pending", nx=True, ex=_INSIGHT_INFLIGHT_TTL_SECONDS)
    if not claimed:
        active_job_id = _decode_redis_value(await arq_pool.get(inflight_key))
        raise ApiError(
            DUPLICATE_RESOURCE,
            "An impact assessment for this event is already in progress.",
            status=409,
            details={"activeJobId": active_job_id},
        )

    try:
        job = await arq_pool.enqueue_job("assess_event_impact", str(event_id), body.focus)
    except Exception as exc:
        await arq_pool.delete(inflight_key)
        raise ApiError(
            ENQUEUE_FAILED,
            "Could not enqueue the assessment job; please retry.",
            status=503,
        ) from exc
    if job is None:
        await arq_pool.delete(inflight_key)
        raise ApiError(
            ENQUEUE_FAILED, "Could not enqueue the assessment job; please retry.", status=503
        )

    job_id = f"arq:{job.job_id}"
    await arq_pool.set(inflight_key, job_id, ex=_INSIGHT_INFLIGHT_TTL_SECONDS)

    # FR-35: audit the on-demand request. ``focus`` is captured here even though the
    # agent does not yet consume it (the reconciled gap above).
    record_audit(
        session,
        action="insight.request",
        resource_type="event",
        user_id=user.id,
        resource_id=event_id,
        detail={
            "event_id": str(event_id),
            "focus": body.focus,
            "job_id": job_id,
            "trigger_source": "manual",
        },
    )
    await session.commit()

    return InsightRequestAccepted(job_id=job_id, event_id=event_id)
