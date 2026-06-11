"""``GET /api/v1/events`` — list extracted events, filterable, newest first (§7.6.2)."""

from __future__ import annotations

import uuid
from datetime import date
from typing import Annotated

from fastapi import APIRouter, Query
from sqlalchemy import DateTime, func, select

from app.api.deps import CurrentUser, DbSession
from app.core.pagination import CursorPage, clamp_limit, decode_keyset, encode_cursor
from app.models.competitor import Competitor
from app.models.document import Document
from app.models.event import Event
from app.schemas.reads import EventResponse

router = APIRouter()


def _to_response(
    ev: Event, competitor_name: str | None, document_title: str | None
) -> EventResponse:
    return EventResponse(
        id=ev.id,
        event_type=ev.event_type,
        title=ev.title,
        summary=ev.summary,
        event_date=ev.event_date,
        confidence=float(ev.confidence),
        competitor_id=ev.competitor_id,
        competitor_name=competitor_name,
        document_id=ev.document_id,
        document_title=document_title,
        payload=ev.payload,
        created_at=ev.created_at,
    )


@router.get("", response_model=CursorPage[EventResponse], summary="List events, newest first")
async def list_events(
    session: DbSession,
    _user: CurrentUser,
    cursor: str | None = Query(default=None),
    limit: int | None = Query(default=None),
    event_type: Annotated[list[str] | None, Query(alias="eventType")] = None,
    competitor_id: Annotated[uuid.UUID | None, Query(alias="competitorId")] = None,
    min_confidence: float = Query(default=0.0, alias="minConfidence", ge=0, le=1),
    from_: Annotated[date | None, Query(alias="from")] = None,
    to: Annotated[date | None, Query(alias="to")] = None,
) -> CursorPage[EventResponse]:
    """Cursor-paginated events sorted ``(event_date DESC, id DESC)`` (§7.6.2).

    ``event_date`` is nullable, so the keyset sorts on
    ``COALESCE(event_date, created_at)`` (the §7.1.1 "coalesce a nullable sort
    column" rule) — undated events fall back to their ingest time, keeping the
    ordering total and the cursor resume well-defined. ``competitorName`` /
    ``documentTitle`` are joined in (competitor is a LEFT JOIN — nullable).

    Filters (all AND-ed): ``eventType`` (repeatable, IN), ``competitorId``,
    ``minConfidence`` (``confidence >=``), ``from``/``to`` (on ``event_date``).
    """
    page = clamp_limit(limit)
    # Nullable sort column → coalesce to a non-null timestamptz for a total order.
    sort_ts = func.coalesce(Event.event_date.cast(DateTime(timezone=True)), Event.created_at)
    stmt = (
        select(Event, Competitor.name, Document.title, sort_ts)
        .join(Document, Document.id == Event.document_id)
        .outerjoin(Competitor, Competitor.id == Event.competitor_id)
        .order_by(sort_ts.desc(), Event.id.desc())
        .limit(page + 1)
    )
    if event_type:
        stmt = stmt.where(Event.event_type.in_(event_type))
    if competitor_id is not None:
        stmt = stmt.where(Event.competitor_id == competitor_id)
    if min_confidence > 0:
        stmt = stmt.where(Event.confidence >= min_confidence)
    if from_ is not None:
        stmt = stmt.where(Event.event_date >= from_)
    if to is not None:
        stmt = stmt.where(Event.event_date <= to)
    if cursor is not None:
        lt, li = decode_keyset(cursor)
        stmt = stmt.where((sort_ts < lt) | ((sort_ts == lt) & (Event.id < li)))

    rows = (await session.execute(stmt)).all()
    has_more = len(rows) > page
    rows = rows[:page]
    items = [_to_response(ev, name, title) for ev, name, title, _ in rows]
    next_cursor = (
        encode_cursor([rows[-1][3].isoformat(), str(rows[-1][0].id)]) if has_more and rows else None
    )
    return CursorPage[EventResponse](items=items, next_cursor=next_cursor, has_more=has_more)
