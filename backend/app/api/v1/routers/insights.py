"""``GET /api/v1/insights`` — list strategic impact insights, newest first (§7.6 / §4.4)."""

from __future__ import annotations

from fastapi import APIRouter, Query
from sqlalchemy import select

from app.api.deps import CurrentUser, DbSession
from app.core.pagination import CursorPage, clamp_limit, decode_keyset, encode_cursor
from app.models.insight import Insight
from app.schemas.reads import InsightResponse

router = APIRouter()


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
