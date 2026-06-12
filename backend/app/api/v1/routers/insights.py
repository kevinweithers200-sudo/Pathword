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
from app.models.trend import Trend
from app.schemas.common import ApiModel
from app.schemas.reads import InsightResponse
from app.services.audit_service import record_audit

router = APIRouter()

# §7.1.2 registry codes for an unknown eventId / trendId on the assessment request.
EVENT_NOT_FOUND = "EVENT_NOT_FOUND"
TREND_NOT_FOUND = "TREND_NOT_FOUND"

# §7.6.5 in-flight guard: a Redis key per target (TTL 10 min) dedupes concurrent
# assessment requests for the same event; the TTL is also the release.
_INSIGHT_INFLIGHT_TTL_SECONDS = 600


class InsightRequest(ApiModel):
    """``POST /api/v1/insights`` body (§7.6.5): exactly one of eventId/trendId, + focus."""

    event_id: uuid.UUID | None = None
    trend_id: uuid.UUID | None = None
    focus: str | None = Field(default=None, max_length=500)


class InsightRequestAccepted(ApiModel):
    """``POST /api/v1/insights`` 202 body (§7.6.5) — echoes the requested subject id."""

    job_id: str
    status: str = "queued"
    event_id: uuid.UUID | None = None
    trend_id: uuid.UUID | None = None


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

    ``focus`` is threaded into the assessment (it steers the assess prompt, §7.6.5). An
    ``eventId`` enqueues ``assess_event_impact``; a ``trendId`` enqueues
    ``assess_trend_impact`` (the trend-assessment path loads the trend + its evidence
    documents and stores a ``trend_assessment`` insight keyed by ``trend_id``).
    """
    if (body.event_id is None) == (body.trend_id is None):
        raise ApiError(
            VALIDATION_ERROR,
            "Provide exactly one of eventId or trendId.",
            status=400,
        )

    # Resolve the requested subject (event or trend) into a uniform shape.
    if body.event_id is not None:
        subject_kind, subject_id = "event", body.event_id
        exists = await session.scalar(select(Event.id).where(Event.id == body.event_id))
        not_found_code, job_fn = EVENT_NOT_FOUND, "assess_event_impact"
    else:
        assert body.trend_id is not None  # narrowed by the exactly-one check (for mypy)
        subject_kind, subject_id = "trend", body.trend_id
        exists = await session.scalar(select(Trend.id).where(Trend.id == body.trend_id))
        not_found_code, job_fn = TREND_NOT_FOUND, "assess_trend_impact"

    if exists is None:
        raise ApiError(
            not_found_code,
            f"No {subject_kind} exists with id {subject_id}.",
            status=404,
            details={f"{subject_kind}Id": str(subject_id)},
        )

    inflight_key = f"insight:inflight:{subject_id}"
    claimed = await arq_pool.set(inflight_key, "pending", nx=True, ex=_INSIGHT_INFLIGHT_TTL_SECONDS)
    if not claimed:
        active_job_id = _decode_redis_value(await arq_pool.get(inflight_key))
        raise ApiError(
            DUPLICATE_RESOURCE,
            f"An impact assessment for this {subject_kind} is already in progress.",
            status=409,
            details={"activeJobId": active_job_id},
        )

    try:
        job = await arq_pool.enqueue_job(job_fn, str(subject_id), body.focus)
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

    # FR-35: audit the on-demand request (the focus steer is threaded into the agent).
    record_audit(
        session,
        action="insight.request",
        resource_type=subject_kind,
        user_id=user.id,
        resource_id=subject_id,
        detail={
            f"{subject_kind}_id": str(subject_id),
            "focus": body.focus,
            "job_id": job_id,
            "trigger_source": "manual",
        },
    )
    await session.commit()

    return InsightRequestAccepted(job_id=job_id, event_id=body.event_id, trend_id=body.trend_id)
