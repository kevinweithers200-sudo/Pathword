"""``/api/v1/documents`` — document feed + per-document detail (§7.6).

The feed (``GET /documents``) is the analyst's chronological stream: cursor-paginated
newest-first by ``published_at`` (NON-NULL, so the keyset is total — no coalesce),
filterable by ``docType`` / ``competitorId`` / ``topicId`` / ``from`` / ``to``, and
restricted to successfully-ingested (``status = 'processed'``) documents. The detail
(``GET /documents/{id}``) returns the full markdown body plus the extracted entities,
classified topics, and events that back the detail-page sidebar tabs.
"""

from __future__ import annotations

import uuid
from datetime import date, timedelta
from typing import Annotated

from fastapi import APIRouter, Query
from sqlalchemy import DateTime, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import CurrentUser, DbSession
from app.core.errors import ApiError
from app.core.pagination import CursorPage, clamp_limit, decode_keyset, encode_cursor
from app.models.competitor import Competitor
from app.models.document import Document
from app.models.event import Event
from app.models.extracted_entity import ExtractedEntity
from app.models.source import Source
from app.models.topic import DocumentTopic, Topic
from app.schemas.reads import (
    DocumentDetail,
    DocumentEntityItem,
    DocumentListItem,
    DocumentTopicItem,
    EventResponse,
)

router = APIRouter()

# §7.1.2 registry code (defined locally like COMPETITOR_NOT_FOUND / ALERT_NOT_FOUND).
DOCUMENT_NOT_FOUND = "DOCUMENT_NOT_FOUND"

# Only fully-ingested documents surface in the feed / detail views.
_PROCESSED = "processed"


def _to_list_item(doc: Document, source_name: str, competitor_name: str | None) -> DocumentListItem:
    return DocumentListItem(
        id=doc.id,
        title=doc.title,
        doc_type=doc.doc_type,
        published_at=doc.published_at,
        source_name=source_name,
        competitor_id=doc.competitor_id,
        competitor_name=competitor_name,
        summary=doc.summary,
        url=doc.url,
        is_synthetic=doc.is_synthetic,
        created_at=doc.created_at,
    )


@router.get("", response_model=CursorPage[DocumentListItem], summary="Document feed, newest first")
async def list_documents(
    session: DbSession,
    _user: CurrentUser,
    cursor: str | None = Query(default=None),
    limit: int | None = Query(default=None),
    doc_type: Annotated[list[str] | None, Query(alias="docType")] = None,
    competitor_id: Annotated[uuid.UUID | None, Query(alias="competitorId")] = None,
    topic_id: Annotated[uuid.UUID | None, Query(alias="topicId")] = None,
    from_: Annotated[date | None, Query(alias="from")] = None,
    to: Annotated[date | None, Query(alias="to")] = None,
) -> CursorPage[DocumentListItem]:
    """Cursor-paginated document feed sorted ``(published_at DESC, id DESC)`` (§7.6).

    ``published_at`` is NOT NULL, so the keyset is total without coalescing.
    ``sourceName`` is an inner join; ``competitorName`` a LEFT JOIN (nullable).
    Filters (all AND-ed): ``docType`` (repeatable, IN), ``competitorId``,
    ``topicId`` (document tagged with that topic), ``from``/``to`` (inclusive,
    on the ``published_at`` calendar day). Only ``status = 'processed'`` rows.
    """
    page = clamp_limit(limit)
    stmt = (
        select(Document, Source.name, Competitor.name)
        .join(Source, Source.id == Document.source_id)
        .outerjoin(Competitor, Competitor.id == Document.competitor_id)
        .where(Document.status == _PROCESSED)
        .order_by(Document.published_at.desc(), Document.id.desc())
        .limit(page + 1)
    )
    if doc_type:
        stmt = stmt.where(Document.doc_type.in_(doc_type))
    if competitor_id is not None:
        stmt = stmt.where(Document.competitor_id == competitor_id)
    if topic_id is not None:
        stmt = stmt.where(
            Document.id.in_(
                select(DocumentTopic.document_id).where(DocumentTopic.topic_id == topic_id)
            )
        )
    if from_ is not None:
        stmt = stmt.where(Document.published_at >= from_)
    if to is not None:
        # Inclusive of the whole `to` calendar day (published_at is a timestamp).
        stmt = stmt.where(Document.published_at < to + timedelta(days=1))
    if cursor is not None:
        lt, li = decode_keyset(cursor)
        stmt = stmt.where(
            (Document.published_at < lt) | ((Document.published_at == lt) & (Document.id < li))
        )

    rows = (await session.execute(stmt)).all()
    has_more = len(rows) > page
    rows = rows[:page]
    items = [_to_list_item(doc, sname, cname) for doc, sname, cname in rows]
    next_cursor = (
        encode_cursor([rows[-1][0].published_at.isoformat(), str(rows[-1][0].id)])
        if has_more and rows
        else None
    )
    return CursorPage[DocumentListItem](items=items, next_cursor=next_cursor, has_more=has_more)


@router.get("/{document_id}", response_model=DocumentDetail, summary="Document detail + tabs")
async def get_document(
    document_id: uuid.UUID,
    session: DbSession,
    _user: CurrentUser,
) -> DocumentDetail:
    """Full document with entities / topics / events for the detail page (§7.6).

    Unknown id → ``404 DOCUMENT_NOT_FOUND``. ``bodyMarkdown`` is ``raw_text``.
    """
    row = (
        await session.execute(
            select(Document, Source.name, Competitor.name)
            .join(Source, Source.id == Document.source_id)
            .outerjoin(Competitor, Competitor.id == Document.competitor_id)
            .where(Document.id == document_id)
        )
    ).first()
    if row is None:
        raise ApiError(
            DOCUMENT_NOT_FOUND,
            "Document not found.",
            status=404,
            details={"documentId": str(document_id)},
        )
    doc, source_name, competitor_name = row

    entities = await _entities(session, document_id)
    topics = await _topics(session, document_id)
    events = await _events(session, document_id)

    return DocumentDetail(
        id=doc.id,
        title=doc.title,
        doc_type=doc.doc_type,
        published_at=doc.published_at,
        source_name=source_name,
        url=doc.url,
        competitor_id=doc.competitor_id,
        competitor_name=competitor_name,
        summary=doc.summary,
        body_markdown=doc.raw_text,
        language=doc.language,
        is_synthetic=doc.is_synthetic,
        metadata=doc.metadata_,
        entities=entities,
        topics=topics,
        events=events,
        created_at=doc.created_at,
    )


async def _entities(session: AsyncSession, document_id: uuid.UUID) -> list[DocumentEntityItem]:
    """Extracted entities for the doc, most-confident / most-mentioned first."""
    rows = (
        (
            await session.execute(
                select(ExtractedEntity)
                .where(ExtractedEntity.document_id == document_id)
                .order_by(
                    ExtractedEntity.confidence.desc(),
                    ExtractedEntity.mention_count.desc(),
                    ExtractedEntity.normalized_name,
                )
            )
        )
        .scalars()
        .all()
    )
    return [
        DocumentEntityItem(
            id=e.id,
            entity_type=e.entity_type,
            name=e.name,
            normalized_name=e.normalized_name,
            competitor_id=e.competitor_id,
            confidence=float(e.confidence),
            mention_count=e.mention_count,
        )
        for e in rows
    ]


async def _topics(session: AsyncSession, document_id: uuid.UUID) -> list[DocumentTopicItem]:
    """Classified topics for the doc, most-confident first."""
    rows = (
        await session.execute(
            select(Topic.id, Topic.name, Topic.slug, DocumentTopic.confidence)
            .join(DocumentTopic, DocumentTopic.topic_id == Topic.id)
            .where(DocumentTopic.document_id == document_id)
            .order_by(DocumentTopic.confidence.desc(), Topic.name)
        )
    ).all()
    return [
        DocumentTopicItem(topic_id=tid, name=name, slug=slug, confidence=float(conf))
        for tid, name, slug, conf in rows
    ]


async def _events(session: AsyncSession, document_id: uuid.UUID) -> list[EventResponse]:
    """Extracted events for the doc (newest first), with joined competitorName."""
    sort_ts = func.coalesce(Event.event_date.cast(DateTime(timezone=True)), Event.created_at)
    rows = (
        await session.execute(
            select(Event, Competitor.name)
            .outerjoin(Competitor, Competitor.id == Event.competitor_id)
            .where(Event.document_id == document_id)
            .order_by(sort_ts.desc(), Event.id.desc())
        )
    ).all()
    return [
        EventResponse(
            id=ev.id,
            event_type=ev.event_type,
            title=ev.title,
            summary=ev.summary,
            event_date=ev.event_date,
            confidence=float(ev.confidence),
            competitor_id=ev.competitor_id,
            competitor_name=cname,
            document_id=ev.document_id,
            document_title=None,
            payload=ev.payload,
            created_at=ev.created_at,
        )
        for ev, cname in rows
    ]
