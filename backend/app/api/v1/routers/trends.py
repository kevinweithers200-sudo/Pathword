"""``/api/v1/trends`` — list trends + per-trend evidence detail (§7.6 / §4.5).

The list backs the trend cards (each with a per-day velocity sparkline); the detail
(``GET /trends/{id}``) backs the evidence drawer, returning the ``trend_documents``
links resolved to documents. The sparkline series is daily in-window document counts
for the trend's signal (its topic, or its competitor), oldest→newest.
"""

from __future__ import annotations

import uuid
from datetime import timedelta

from fastapi import APIRouter, Query
from sqlalchemy import Date, cast, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import CurrentUser, DbSession
from app.core.errors import ApiError
from app.core.pagination import CursorPage, clamp_limit, decode_keyset, encode_cursor
from app.models.competitor import Competitor
from app.models.document import Document
from app.models.topic import DocumentTopic, Topic
from app.models.trend import Trend, TrendDocument
from app.schemas.reads import TrendDetail, TrendEvidenceItem, TrendResponse

router = APIRouter()

# §7.1.2 registry code (defined locally like COMPETITOR_NOT_FOUND / DOCUMENT_NOT_FOUND).
TREND_NOT_FOUND = "TREND_NOT_FOUND"


async def _velocity_series(session: AsyncSession, trend: Trend) -> list[int]:
    """Daily in-window document counts for the trend's signal, oldest→newest.

    Counts ``processed`` documents per calendar day across the trend's
    ``[window_start, window_end]`` (inclusive), filtered to the trend's topic (via
    ``document_topics``) or, failing that, its competitor. Missing days are 0-filled
    so the returned series is exactly ``window_end - window_start + 1`` long.
    """
    day = cast(Document.published_at, Date)
    stmt = select(day, func.count()).where(
        Document.status == "processed",
        day >= trend.window_start,
        day <= trend.window_end,
    )
    if trend.topic_id is not None:
        stmt = stmt.join(DocumentTopic, DocumentTopic.document_id == Document.id).where(
            DocumentTopic.topic_id == trend.topic_id
        )
    elif trend.competitor_id is not None:
        stmt = stmt.where(Document.competitor_id == trend.competitor_id)
    stmt = stmt.group_by(day)
    counts = {row[0]: int(row[1]) for row in (await session.execute(stmt)).all()}

    series: list[int] = []
    cursor_day = trend.window_start
    while cursor_day <= trend.window_end:
        series.append(counts.get(cursor_day, 0))
        cursor_day = cursor_day + timedelta(days=1)
    return series


async def _to_response(session: AsyncSession, t: Trend) -> TrendResponse:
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
        velocity_series=await _velocity_series(session, t),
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
    """Cursor-paginated trends, ``(created_at DESC, id DESC)`` (§7.1.1).

    Each item carries a ``velocitySeries`` (one bounded query per trend, so the
    per-page count is capped by ``limit`` — fine at MVP trend volumes).
    """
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
    items = [await _to_response(session, r) for r in rows]
    next_cursor = (
        encode_cursor([rows[-1].created_at.isoformat(), str(rows[-1].id)])
        if has_more and rows
        else None
    )
    return CursorPage[TrendResponse](items=items, next_cursor=next_cursor, has_more=has_more)


@router.get("/{trend_id}", response_model=TrendDetail, summary="Trend detail + evidence documents")
async def get_trend(
    trend_id: uuid.UUID,
    session: DbSession,
    _user: CurrentUser,
) -> TrendDetail:
    """A single trend with its ``trend_documents`` evidence (§4.5). Unknown → 404."""
    trend = (await session.execute(select(Trend).where(Trend.id == trend_id))).scalar_one_or_none()
    if trend is None:
        raise ApiError(
            TREND_NOT_FOUND,
            "Trend not found.",
            status=404,
            details={"trendId": str(trend_id)},
        )

    topic_name = (
        await session.scalar(select(Topic.name).where(Topic.id == trend.topic_id))
        if trend.topic_id is not None
        else None
    )
    competitor_name = (
        await session.scalar(select(Competitor.name).where(Competitor.id == trend.competitor_id))
        if trend.competitor_id is not None
        else None
    )

    evidence_rows = (
        await session.execute(
            select(Document, TrendDocument.weight, Competitor.name)
            .join(TrendDocument, TrendDocument.document_id == Document.id)
            .outerjoin(Competitor, Competitor.id == Document.competitor_id)
            .where(TrendDocument.trend_id == trend_id)
            .order_by(Document.published_at.desc())
        )
    ).all()
    evidence = [
        TrendEvidenceItem(
            document_id=doc.id,
            title=doc.title,
            doc_type=doc.doc_type,
            published_at=doc.published_at,
            competitor_id=doc.competitor_id,
            competitor_name=cname,
            weight=float(weight),
        )
        for doc, weight, cname in evidence_rows
    ]

    return TrendDetail(
        id=trend.id,
        title=trend.title,
        description=trend.description,
        status=trend.status,
        z_score=float(trend.z_score),
        doc_count=trend.doc_count,
        window_start=trend.window_start,
        window_end=trend.window_end,
        topic_id=trend.topic_id,
        topic_name=topic_name,
        competitor_id=trend.competitor_id,
        competitor_name=competitor_name,
        first_detected_at=trend.first_detected_at,
        last_evaluated_at=trend.last_evaluated_at,
        velocity_series=await _velocity_series(session, trend),
        evidence=evidence,
        created_at=trend.created_at,
    )
