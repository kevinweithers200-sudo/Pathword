"""``GET /api/v1/topics`` — list the topic taxonomy with document counts (§7.6).

Backs the feed filter's topic dropdown and any topic chips. The taxonomy is small
(the fixed 10-topic set), so this returns a plain list rather than a cursor page.
"""

from __future__ import annotations

from fastapi import APIRouter
from sqlalchemy import func, select

from app.api.deps import CurrentUser, DbSession
from app.models.topic import DocumentTopic, Topic
from app.schemas.reads import TopicResponse

router = APIRouter()


@router.get("", response_model=list[TopicResponse], summary="List topics with document counts")
async def list_topics(session: DbSession, _user: CurrentUser) -> list[TopicResponse]:
    """All topics, alphabetical, each with its tagged-document count (§7.6)."""
    doc_count = func.count(DocumentTopic.document_id)
    rows = (
        await session.execute(
            select(Topic.id, Topic.name, Topic.slug, Topic.description, doc_count)
            .outerjoin(DocumentTopic, DocumentTopic.topic_id == Topic.id)
            .group_by(Topic.id, Topic.name, Topic.slug, Topic.description)
            .order_by(Topic.name)
        )
    ).all()
    return [
        TopicResponse(id=tid, name=name, slug=slug, description=desc, document_count=int(count))
        for tid, name, slug, desc, count in rows
    ]
