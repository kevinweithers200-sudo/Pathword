"""Integration tests for the topics list + trend detail endpoints (§7.6 / §4.5).

Covers ``GET /topics`` (document counts), ``GET /trends/{id}`` evidence + velocity
series, the velocity series on the list items, and the trend 404 path.
"""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime
from decimal import Decimal

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.routers.topics import list_topics
from app.api.v1.routers.trends import get_trend, list_trends
from app.core.errors import ApiError
from app.models.competitor import Competitor
from app.models.document import Document
from app.models.source import Source
from app.models.topic import DocumentTopic, Topic
from app.models.trend import Trend, TrendDocument
from app.models.user import User

pytestmark = pytest.mark.integration

_WIN_START = date(2026, 6, 1)
_WIN_END = date(2026, 6, 7)


async def _user(session: AsyncSession) -> User:
    u = User(
        email=f"tt-{uuid.uuid4()}@pathword.test",
        password_hash="x",
        full_name="TT User",
        role="analyst",
        is_active=True,
    )
    session.add(u)
    await session.flush()
    return u


async def _seed(session: AsyncSession) -> dict[str, uuid.UUID]:
    source = Source(name=f"src-{uuid.uuid4()}", source_type="mock", source_key="mock")
    comp = Competitor(
        name=f"Plaid {uuid.uuid4().hex[:6]}",
        slug=f"pl-{uuid.uuid4().hex[:6]}",
        website_url="https://plaid.com",
        description="Synthetic data network.",
    )
    topic = Topic(name=f"Payments {uuid.uuid4().hex[:6]}", slug=f"pay-{uuid.uuid4().hex[:6]}")
    session.add_all([source, comp, topic])
    await session.flush()

    # Two in-window docs (2026-06-02 and 2026-06-04) tagged with the topic.
    doc_ids: list[uuid.UUID] = []
    for day in (date(2026, 6, 2), date(2026, 6, 4)):
        doc = Document(
            source_id=source.id,
            competitor_id=comp.id,
            doc_type="press_release",
            title=f"Doc {uuid.uuid4().hex[:6]}",
            published_at=datetime(day.year, day.month, day.day, tzinfo=UTC),
            raw_text="Synthetic payments body.",
            content_hash=f"{uuid.uuid4().hex}{uuid.uuid4().hex}"[:64],
            language="en",
            status="processed",
            is_synthetic=True,
        )
        session.add(doc)
        await session.flush()
        session.add(DocumentTopic(document_id=doc.id, topic_id=topic.id, confidence=Decimal("0.9")))
        doc_ids.append(doc.id)

    trend = Trend(
        topic_id=topic.id,
        competitor_id=None,
        title="Payments momentum",
        description="Synthetic velocity trend.",
        status="active",
        z_score=Decimal("2.8"),
        doc_count=len(doc_ids),
        window_start=_WIN_START,
        window_end=_WIN_END,
    )
    session.add(trend)
    await session.flush()
    for did in doc_ids:
        session.add(TrendDocument(trend_id=trend.id, document_id=did, weight=Decimal("1.0")))
    await session.flush()
    return {"topic": topic.id, "trend": trend.id, "doc0": doc_ids[0]}


async def test_list_topics_with_counts(db_session: AsyncSession) -> None:
    session = db_session
    user = await _user(session)
    ids = await _seed(session)

    topics = await list_topics(session, user)
    seeded = next(t for t in topics if t.id == ids["topic"])
    assert seeded.document_count == 2


async def test_trend_detail_evidence_and_velocity(db_session: AsyncSession) -> None:
    session = db_session
    user = await _user(session)
    ids = await _seed(session)

    detail = await get_trend(ids["trend"], session, user)
    assert detail.id == ids["trend"]
    assert detail.topic_name is not None
    # Evidence resolves both linked documents.
    assert len(detail.evidence) == 2
    assert ids["doc0"] in {e.document_id for e in detail.evidence}
    # 7-day inclusive window → 7 daily buckets; the two docs land on 2 of them.
    assert len(detail.velocity_series) == 7
    assert sum(detail.velocity_series) == 2


async def test_list_trends_carries_velocity(db_session: AsyncSession) -> None:
    session = db_session
    user = await _user(session)
    ids = await _seed(session)

    page = await list_trends(
        session, user, cursor=None, limit=None, status=None, competitor_id=None
    )
    item = next(t for t in page.items if t.id == ids["trend"])
    assert len(item.velocity_series) == 7
    assert sum(item.velocity_series) == 2


async def test_trend_detail_unknown_id_404(db_session: AsyncSession) -> None:
    session = db_session
    user = await _user(session)
    with pytest.raises(ApiError) as excinfo:
        await get_trend(uuid.uuid4(), session, user)
    assert excinfo.value.status == 404
    assert excinfo.value.code == "TREND_NOT_FOUND"
