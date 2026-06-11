"""``/api/v1/competitors`` — list + per-competitor profile aggregation (§7.6 / §7.6.1)."""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime, timedelta

from fastapi import APIRouter, Query
from sqlalchemy import DateTime, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import CurrentUser, DbSession
from app.core.errors import ApiError
from app.core.pagination import CursorPage, clamp_limit, decode_keyset, encode_cursor
from app.models.competitor import Competitor
from app.models.document import Document
from app.models.event import Event
from app.models.topic import DocumentTopic, Topic
from app.schemas.reads import (
    CompetitorProfile,
    CompetitorResponse,
    CompetitorStats,
    RecentEventItem,
    TopTopicStat,
    WeekActivityStat,
)

router = APIRouter()

# §7.1.2 registry code (defined locally like ALERT_NOT_FOUND / BRIEFING_NOT_FOUND).
COMPETITOR_NOT_FOUND = "COMPETITOR_NOT_FOUND"

# §7.6.1 profile window: trailing 90 days for the stats aggregates.
_WINDOW_DAYS = 90
# recentEvents cap (newest first); full history lives at GET /events?competitorId=.
_RECENT_EVENTS_LIMIT = 10
# topTopics cap (also reused as the derived `segments` — see get_competitor).
_TOP_TOPICS_LIMIT = 5


def _to_list_item(c: Competitor) -> CompetitorResponse:
    return CompetitorResponse(
        id=c.id,
        name=c.name,
        slug=c.slug,
        description=c.description,
        website=c.website_url,
        ticker=c.ticker,
        is_tracked=c.is_tracked,
        created_at=c.created_at,
        updated_at=c.updated_at,
    )


@router.get("", response_model=CursorPage[CompetitorResponse], summary="List competitors")
async def list_competitors(
    session: DbSession,
    _user: CurrentUser,
    cursor: str | None = Query(default=None),
    limit: int | None = Query(default=None),
) -> CursorPage[CompetitorResponse]:
    """Cursor-paginated competitors, ``(created_at DESC, id DESC)`` (§7.1.1)."""
    page = clamp_limit(limit)
    stmt = (
        select(Competitor)
        .order_by(Competitor.created_at.desc(), Competitor.id.desc())
        .limit(page + 1)
    )
    if cursor is not None:
        lt, li = decode_keyset(cursor)
        stmt = stmt.where(
            (Competitor.created_at < lt) | ((Competitor.created_at == lt) & (Competitor.id < li))
        )
    rows = list((await session.execute(stmt)).scalars().all())
    has_more = len(rows) > page
    rows = rows[:page]
    next_cursor = (
        encode_cursor([rows[-1].created_at.isoformat(), str(rows[-1].id)])
        if has_more and rows
        else None
    )
    return CursorPage[CompetitorResponse](
        items=[_to_list_item(r) for r in rows], next_cursor=next_cursor, has_more=has_more
    )


@router.get(
    "/{competitor_id}", response_model=CompetitorProfile, summary="Competitor profile + stats"
)
async def get_competitor(
    competitor_id: uuid.UUID,
    session: DbSession,
    _user: CurrentUser,
) -> CompetitorProfile:
    """Profile + capped recent events + windowed stats (§7.6.1).

    ``segments`` has no column on ``competitors``; it is derived from the
    competitor's most-associated topic names (the same aggregate as
    ``stats.topTopics``). Unknown id → ``404 COMPETITOR_NOT_FOUND``.
    """
    competitor = (
        await session.execute(select(Competitor).where(Competitor.id == competitor_id))
    ).scalar_one_or_none()
    if competitor is None:
        raise ApiError(
            COMPETITOR_NOT_FOUND,
            "Competitor not found.",
            status=404,
            details={"competitorId": str(competitor_id)},
        )

    recent = await _recent_events(session, competitor_id)
    stats = await _profile_stats(session, competitor_id)
    segments = [t.name for t in stats.top_topics]  # derived; no segments column.

    return CompetitorProfile(
        id=competitor.id,
        name=competitor.name,
        description=competitor.description,
        website=competitor.website_url,
        segments=segments,
        recent_events=recent,
        stats=stats,
        created_at=competitor.created_at,
        updated_at=competitor.updated_at,
    )


async def _recent_events(session: AsyncSession, cid: uuid.UUID) -> list[RecentEventItem]:
    """The competitor's most recent events (capped, newest first; §7.6.1)."""
    sort_ts = func.coalesce(Event.event_date.cast(DateTime(timezone=True)), Event.created_at)
    rows = (
        (
            await session.execute(
                select(Event)
                .where(Event.competitor_id == cid)
                .order_by(sort_ts.desc(), Event.id.desc())
                .limit(_RECENT_EVENTS_LIMIT)
            )
        )
        .scalars()
        .all()
    )
    return [
        RecentEventItem(
            id=e.id,
            event_type=e.event_type,
            title=e.title,
            event_date=e.event_date,
            confidence=float(e.confidence),
            document_id=e.document_id,
        )
        for e in rows
    ]


async def _profile_stats(session: AsyncSession, cid: uuid.UUID) -> CompetitorStats:
    """SQL aggregates over the trailing ``_WINDOW_DAYS`` (§7.6.1 ``stats``)."""
    cutoff_dt = datetime.now(UTC) - timedelta(days=_WINDOW_DAYS)
    cutoff_date = cutoff_dt.date()

    document_count = (
        await session.scalar(
            select(func.count())
            .select_from(Document)
            .where(Document.competitor_id == cid, Document.published_at >= cutoff_dt)
        )
    ) or 0

    event_type_rows = (
        await session.execute(
            select(Event.event_type, func.count())
            .where(Event.competitor_id == cid, Event.event_date >= cutoff_date)
            .group_by(Event.event_type)
        )
    ).all()
    event_counts_by_type = {etype: int(count) for etype, count in event_type_rows}

    doc_count_expr = func.count(func.distinct(Document.id))
    topic_rows = (
        await session.execute(
            select(Topic.id, Topic.name, doc_count_expr)
            .join(DocumentTopic, DocumentTopic.topic_id == Topic.id)
            .join(Document, Document.id == DocumentTopic.document_id)
            .where(Document.competitor_id == cid, Document.published_at >= cutoff_dt)
            .group_by(Topic.id, Topic.name)
            .order_by(doc_count_expr.desc(), Topic.name)
            .limit(_TOP_TOPICS_LIMIT)
        )
    ).all()
    top_topics = [
        TopTopicStat(topic_id=tid, name=name, document_count=int(count))
        for tid, name, count in topic_rows
    ]

    activity_by_week = await _activity_by_week(session, cid, cutoff_dt, cutoff_date)

    return CompetitorStats(
        window_days=_WINDOW_DAYS,
        document_count=int(document_count),
        event_counts_by_type=event_counts_by_type,
        top_topics=top_topics,
        activity_by_week=activity_by_week,
    )


async def _activity_by_week(
    session: AsyncSession, cid: uuid.UUID, cutoff_dt: datetime, cutoff_date: date
) -> list[WeekActivityStat]:
    """Per-ISO-week document + event counts within the window, merged by week."""
    doc_week = func.date_trunc("week", Document.published_at)
    doc_rows = (
        await session.execute(
            select(doc_week, func.count())
            .where(Document.competitor_id == cid, Document.published_at >= cutoff_dt)
            .group_by(doc_week)
        )
    ).all()
    event_week = func.date_trunc("week", Event.event_date.cast(DateTime(timezone=True)))
    event_rows = (
        await session.execute(
            select(event_week, func.count())
            .where(Event.competitor_id == cid, Event.event_date >= cutoff_date)
            .group_by(event_week)
        )
    ).all()

    by_week: dict[date, dict[str, int]] = {}
    for week_ts, count in doc_rows:
        by_week.setdefault(week_ts.date(), {"documents": 0, "events": 0})["documents"] = int(count)
    for week_ts, count in event_rows:
        by_week.setdefault(week_ts.date(), {"documents": 0, "events": 0})["events"] = int(count)
    return [
        WeekActivityStat(week_start=wk, documents=v["documents"], events=v["events"])
        for wk, v in sorted(by_week.items())
    ]
