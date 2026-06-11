"""Integration tests for the Phase-4 events + competitors read endpoints (§7.6.1/§7.6.2).

Drives the ``events`` / ``competitors`` router handlers directly against the
transactional ``db_session``. Verifies the event list filters (eventType,
minConfidence), the competitor list envelope, and the competitor profile
aggregation (recent events, windowed stats: document count, event counts by type,
top topics, derived segments) plus the 404 path.
"""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime
from decimal import Decimal

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.routers.competitors import get_competitor, list_competitors
from app.api.v1.routers.events import list_events
from app.core.errors import ApiError
from app.models.competitor import Competitor
from app.models.document import Document
from app.models.event import Event
from app.models.source import Source
from app.models.topic import DocumentTopic, Topic
from app.models.user import User

pytestmark = pytest.mark.integration

_PUBLISHED = datetime(2026, 6, 10, tzinfo=UTC)
_EVENT_DATE = date(2026, 6, 10)


async def _user(session: AsyncSession) -> User:
    u = User(
        email=f"reads-{uuid.uuid4()}@pathword.test",
        password_hash="x",
        full_name="Reads User",
        role="analyst",
        is_active=True,
    )
    session.add(u)
    await session.flush()
    return u


async def _doc(session: AsyncSession, source_id: uuid.UUID, competitor_id: uuid.UUID) -> Document:
    doc = Document(
        source_id=source_id,
        competitor_id=competitor_id,
        doc_type="press_release",
        title=f"Doc {uuid.uuid4().hex[:6]}",
        url=f"https://mock.pathword.local/{uuid.uuid4().hex}",
        published_at=_PUBLISHED,
        raw_text="Synthetic body about embedded finance.",
        content_hash=f"{uuid.uuid4().hex}{uuid.uuid4().hex}"[:64],
        language="en",
        status="processed",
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

    d1 = await _doc(session, source.id, comp.id)
    d2 = await _doc(session, source.id, comp.id)
    session.add_all(
        [
            DocumentTopic(document_id=d1.id, topic_id=topic.id, confidence=Decimal("0.900")),
            DocumentTopic(document_id=d2.id, topic_id=topic.id, confidence=Decimal("0.800")),
        ]
    )

    launch = Event(
        document_id=d1.id,
        competitor_id=comp.id,
        event_type="product_launch",
        title="Stripe launches Embedded Lending API",
        summary="Synthetic product launch.",
        event_date=_EVENT_DATE,
        confidence=Decimal("0.920"),
    )
    partnership = Event(
        document_id=d2.id,
        competitor_id=comp.id,
        event_type="partnership",
        title="Stripe partners with a synthetic bank",
        summary="Synthetic partnership.",
        event_date=_EVENT_DATE,
        confidence=Decimal("0.500"),
    )
    session.add_all([launch, partnership])
    await session.flush()
    return {
        "competitor": comp.id,
        "topic": topic.id,
        "launch": launch.id,
        "partnership": partnership.id,
    }


async def test_list_events_filters(db_session: AsyncSession) -> None:
    session = db_session
    user = await _user(session)
    ids = await _seed(session)

    everything = await list_events(
        session,
        user,
        cursor=None,
        limit=None,
        event_type=None,
        competitor_id=ids["competitor"],
        min_confidence=0.0,
        from_=None,
        to=None,
    )
    got = {e.id for e in everything.items}
    assert {ids["launch"], ids["partnership"]} <= got
    # The join carries competitorName + documentTitle.
    launch_item = next(e for e in everything.items if e.id == ids["launch"])
    assert launch_item.competitor_name is not None
    assert launch_item.document_title is not None

    # eventType filter (repeatable IN).
    launches = await list_events(
        session,
        user,
        cursor=None,
        limit=None,
        event_type=["product_launch"],
        competitor_id=ids["competitor"],
        min_confidence=0.0,
        from_=None,
        to=None,
    )
    assert {e.id for e in launches.items} == {ids["launch"]}

    # minConfidence filter excludes the 0.50 partnership.
    high = await list_events(
        session,
        user,
        cursor=None,
        limit=None,
        event_type=None,
        competitor_id=ids["competitor"],
        min_confidence=0.8,
        from_=None,
        to=None,
    )
    assert ids["launch"] in {e.id for e in high.items}
    assert ids["partnership"] not in {e.id for e in high.items}


async def test_list_competitors(db_session: AsyncSession) -> None:
    session = db_session
    user = await _user(session)
    ids = await _seed(session)

    listed = await list_competitors(session, user, cursor=None, limit=None)
    assert ids["competitor"] in {c.id for c in listed.items}


async def test_competitor_profile_aggregates(db_session: AsyncSession) -> None:
    session = db_session
    user = await _user(session)
    ids = await _seed(session)

    profile = await get_competitor(ids["competitor"], session, user)

    assert profile.id == ids["competitor"]
    assert profile.website == "https://stripe.com"
    # recentEvents carries both seeded events.
    assert {e.id for e in profile.recent_events} >= {ids["launch"], ids["partnership"]}
    # Windowed stats.
    assert profile.stats.window_days == 90
    assert profile.stats.document_count >= 2
    assert profile.stats.event_counts_by_type.get("product_launch") == 1
    assert profile.stats.event_counts_by_type.get("partnership") == 1
    # topTopics + derived segments both reflect the seeded topic (2 docs).
    top = next(t for t in profile.stats.top_topics if t.topic_id == ids["topic"])
    assert top.document_count == 2
    assert top.name in profile.segments
    # activityByWeek has at least the one week the docs/events fall in.
    assert any(w.documents >= 2 for w in profile.stats.activity_by_week)


async def test_competitor_profile_unknown_id_404(db_session: AsyncSession) -> None:
    session = db_session
    user = await _user(session)
    with pytest.raises(ApiError) as excinfo:
        await get_competitor(uuid.uuid4(), session, user)
    assert excinfo.value.status == 404
    assert excinfo.value.code == "COMPETITOR_NOT_FOUND"
