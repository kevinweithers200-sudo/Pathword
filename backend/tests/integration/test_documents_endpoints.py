"""Integration tests for the documents read endpoints (§7.6).

Drives the ``documents`` router handlers directly against the transactional
``db_session``. Verifies the feed envelope + filters (docType, competitorId,
topicId) restricted to ``status='processed'``, and the detail payload
(bodyMarkdown + entities/topics/events tabs) plus the 404 path.
"""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime
from decimal import Decimal

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.routers.documents import get_document, list_documents
from app.core.errors import ApiError
from app.models.competitor import Competitor
from app.models.document import Document
from app.models.event import Event
from app.models.extracted_entity import ExtractedEntity
from app.models.source import Source
from app.models.topic import DocumentTopic, Topic
from app.models.user import User

pytestmark = pytest.mark.integration

_PUBLISHED = datetime(2026, 6, 10, tzinfo=UTC)
_EVENT_DATE = date(2026, 6, 10)


async def _user(session: AsyncSession) -> User:
    u = User(
        email=f"docs-{uuid.uuid4()}@pathword.test",
        password_hash="x",
        full_name="Docs User",
        role="analyst",
        is_active=True,
    )
    session.add(u)
    await session.flush()
    return u


async def _doc(
    session: AsyncSession,
    source_id: uuid.UUID,
    competitor_id: uuid.UUID | None,
    *,
    doc_type: str = "press_release",
    status: str = "processed",
) -> Document:
    doc = Document(
        source_id=source_id,
        competitor_id=competitor_id,
        doc_type=doc_type,
        title=f"Doc {uuid.uuid4().hex[:6]}",
        url=f"https://mock.pathword.local/{uuid.uuid4().hex}",
        published_at=_PUBLISHED,
        raw_text="# Heading\n\nSynthetic markdown body about embedded finance.",
        summary="A short synthetic summary.",
        content_hash=f"{uuid.uuid4().hex}{uuid.uuid4().hex}"[:64],
        language="en",
        status=status,
        is_synthetic=True,
    )
    session.add(doc)
    await session.flush()
    return doc


async def _seed(session: AsyncSession) -> dict[str, uuid.UUID]:
    source = Source(name=f"src-{uuid.uuid4()}", source_type="mock", source_key="mock")
    comp = Competitor(
        name=f"Stripe {uuid.uuid4().hex[:6]}",
        slug=f"st-{uuid.uuid4().hex[:6]}",
        website_url="https://stripe.com",
        description="Synthetic payments platform.",
    )
    session.add_all([source, comp])
    await session.flush()

    topic = Topic(
        name=f"Embedded Finance {uuid.uuid4().hex[:6]}", slug=f"ef-{uuid.uuid4().hex[:6]}"
    )
    session.add(topic)
    await session.flush()

    pr = await _doc(session, source.id, comp.id, doc_type="press_release")
    earnings = await _doc(session, source.id, comp.id, doc_type="earnings_call")
    # A failed doc that must NOT appear in the feed.
    failed = await _doc(session, source.id, comp.id, doc_type="press_release", status="failed")

    session.add_all(
        [
            DocumentTopic(document_id=pr.id, topic_id=topic.id, confidence=Decimal("0.910")),
            ExtractedEntity(
                document_id=pr.id,
                entity_type="company",
                name="Stripe",
                normalized_name="stripe",
                competitor_id=comp.id,
                confidence=Decimal("0.990"),
                mention_count=4,
            ),
            Event(
                document_id=pr.id,
                competitor_id=comp.id,
                event_type="product_launch",
                title="Stripe launches Embedded Lending API",
                summary="Synthetic product launch.",
                event_date=_EVENT_DATE,
                confidence=Decimal("0.920"),
            ),
        ]
    )
    await session.flush()
    return {
        "source": source.id,
        "competitor": comp.id,
        "topic": topic.id,
        "pr": pr.id,
        "earnings": earnings.id,
        "failed": failed.id,
    }


async def test_list_documents_feed_and_filters(db_session: AsyncSession) -> None:
    session = db_session
    user = await _user(session)
    ids = await _seed(session)

    everything = await list_documents(
        session,
        user,
        cursor=None,
        limit=None,
        doc_type=None,
        competitor_id=ids["competitor"],
        topic_id=None,
        from_=None,
        to=None,
    )
    got = {d.id for d in everything.items}
    assert {ids["pr"], ids["earnings"]} <= got
    # The failed doc is excluded (status != 'processed').
    assert ids["failed"] not in got
    # The join carries sourceName + competitorName.
    pr_item = next(d for d in everything.items if d.id == ids["pr"])
    assert pr_item.source_name is not None
    assert pr_item.competitor_name is not None

    # docType filter (repeatable IN).
    earnings_only = await list_documents(
        session,
        user,
        cursor=None,
        limit=None,
        doc_type=["earnings_call"],
        competitor_id=ids["competitor"],
        topic_id=None,
        from_=None,
        to=None,
    )
    assert {d.id for d in earnings_only.items} == {ids["earnings"]}

    # topicId filter — only the press release is tagged.
    tagged = await list_documents(
        session,
        user,
        cursor=None,
        limit=None,
        doc_type=None,
        competitor_id=None,
        topic_id=ids["topic"],
        from_=None,
        to=None,
    )
    assert {d.id for d in tagged.items} == {ids["pr"]}


async def test_document_detail_tabs(db_session: AsyncSession) -> None:
    session = db_session
    user = await _user(session)
    ids = await _seed(session)

    detail = await get_document(ids["pr"], session, user)

    assert detail.id == ids["pr"]
    assert detail.body_markdown.startswith("# Heading")
    assert detail.is_synthetic is True
    assert detail.competitor_name is not None
    # Each sidebar tab has at least its seeded row.
    assert any(e.normalized_name == "stripe" for e in detail.entities)
    assert any(t.topic_id == ids["topic"] for t in detail.topics)
    assert any(ev.event_type == "product_launch" for ev in detail.events)


async def test_document_detail_unknown_id_404(db_session: AsyncSession) -> None:
    session = db_session
    user = await _user(session)
    with pytest.raises(ApiError) as excinfo:
        await get_document(uuid.uuid4(), session, user)
    assert excinfo.value.status == 404
    assert excinfo.value.code == "DOCUMENT_NOT_FOUND"
