"""``GET /api/v1/trends`` — list detected trends, newest first (§7.6 / §4.5)."""

from __future__ import annotations

from fastapi import APIRouter, Query
from sqlalchemy import select

from app.api.deps import CurrentUser, DbSession
from app.core.pagination import CursorPage, clamp_limit, decode_keyset, encode_cursor
from app.models.trend import Trend
from app.schemas.reads import TrendResponse

router = APIRouter()


def _to_response(t: Trend) -> TrendResponse:
    return TrendResponse(
        id=t.id,
        title=t.title,
        description=t.description,
        status=t.status,
        z_score=float(t.z_score),
        doc_count=t.doc_count,
        window_start=t.window_start,
        window_end=t.window_end,
        topic_id=t.topic_id,
        competitor_id=t.competitor_id,
        first_detected_at=t.first_detected_at,
        last_evaluated_at=t.last_evaluated_at,
        created_at=t.created_at,
    )


@router.get("", response_model=CursorPage[TrendResponse], summary="List trends, newest first")
async def list_trends(
    session: DbSession,
    _user: CurrentUser,
    cursor: str | None = Query(default=None),
    limit: int | None = Query(default=None),
    status: str | None = Query(default=None, description="Filter by trend status."),
    competitor_id: str | None = Query(default=None, alias="competitorId"),
) -> CursorPage[TrendResponse]:
    """Cursor-paginated trends, ``(created_at DESC, id DESC)`` (§7.1.1)."""
    page = clamp_limit(limit)
    stmt = select(Trend).order_by(Trend.created_at.desc(), Trend.id.desc()).limit(page + 1)
    if status is not None:
        stmt = stmt.where(Trend.status == status)
    if competitor_id is not None:
        stmt = stmt.where(Trend.competitor_id == competitor_id)
    if cursor is not None:
        lt, li = decode_keyset(cursor)
        stmt = stmt.where((Trend.created_at < lt) | ((Trend.created_at == lt) & (Trend.id < li)))
    rows = list((await session.execute(stmt)).scalars().all())
    has_more = len(rows) > page
    rows = rows[:page]
    next_cursor = (
        encode_cursor([rows[-1].created_at.isoformat(), str(rows[-1].id)])
        if has_more and rows
        else None
    )
    return CursorPage[TrendResponse](
        items=[_to_response(r) for r in rows], next_cursor=next_cursor, has_more=has_more
    )
