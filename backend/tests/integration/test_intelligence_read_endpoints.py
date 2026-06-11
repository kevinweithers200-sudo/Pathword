"""Integration tests for the Phase-4 read endpoints (P4 / §7.6).

Drives the trends / insights / alerts / briefings router handlers directly against the
transactional ``db_session`` (the HTTP + auth layer is already covered by the search /
chat API tests). Verifies the list envelopes, filters, the alert acknowledge
transition + unread count, and the briefing latest-per-persona lookup.
"""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime
from decimal import Decimal

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.routers.alerts import (
    AcknowledgeAlertRequest,
    list_alerts,
    unread_count,
    update_alert,
)
from app.api.v1.routers.briefings import latest_briefing, list_briefings
from app.api.v1.routers.insights import list_insights
from app.api.v1.routers.trends import list_trends
from app.models.alert import Alert
from app.models.briefing import Briefing
from app.models.competitor import Competitor
from app.models.insight import Insight
from app.models.trend import Trend
from app.models.user import User

pytestmark = pytest.mark.integration


async def _user(session: AsyncSession, role: str = "analyst") -> User:
    u = User(
        email=f"read-{uuid.uuid4()}@pathword.test",
        password_hash="x",
        full_name="Read User",
        role=role,
        is_active=True,
    )
    session.add(u)
    await session.flush()
    return u


async def _seed(session: AsyncSession) -> dict[str, uuid.UUID]:
    comp = Competitor(name=f"Stripe {uuid.uuid4().hex[:6]}", slug=f"st-{uuid.uuid4().hex[:6]}")
    session.add(comp)
    await session.flush()
    trend = Trend(
        competitor_id=comp.id,
        title="Embedded finance surge",
        description="Velocity up.",
        status="active",
        z_score=Decimal("3.5000"),
        doc_count=11,
        window_start=date(2026, 6, 4),
        window_end=date(2026, 6, 11),
        first_detected_at=datetime(2026, 6, 11, tzinfo=UTC),
        last_evaluated_at=datetime(2026, 6, 11, tzinfo=UTC),
    )
    insight = Insight(
        insight_type="impact_assessment",
        title="Impact: Stripe lending",
        body_markdown="## Impact\n- ...",
        impact_level="high",
        confidence=Decimal("0.800"),
    )
    briefing = Briefing(
        briefing_date=date(2026, 6, 11),
        persona="executive",
        title="Exec briefing",
        body_markdown="## Exec\n- ...",
        stats={"documentCount": 3},
    )
    session.add_all([trend, insight, briefing])
    await session.flush()
    alert = Alert(trend_id=trend.id, title="Alert: surge", body="Watch it.", severity="high")
    session.add(alert)
    await session.flush()
    return {"trend": trend.id, "insight": insight.id, "briefing": briefing.id, "alert": alert.id}


async def test_list_endpoints_return_seeded_rows(db_session: AsyncSession) -> None:
    session = db_session
    user = await _user(session)
    ids = await _seed(session)

    trends = await list_trends(
        session, user, cursor=None, limit=None, status=None, competitor_id=None
    )
    assert ids["trend"] in {t.id for t in trends.items}
    # Status filter excludes non-matching.
    fading = await list_trends(
        session, user, cursor=None, limit=None, status="fading", competitor_id=None
    )
    assert fading.items == []

    insights = await list_insights(
        session, user, cursor=None, limit=None, event_id=None, competitor_id=None
    )
    assert ids["insight"] in {i.id for i in insights.items}

    alerts = await list_alerts(session, user, cursor=None, limit=None, severity=None, status=None)
    assert ids["alert"] in {a.id for a in alerts.items}
    low = await list_alerts(session, user, cursor=None, limit=None, severity="low", status=None)
    assert low.items == []


async def test_alert_acknowledge_and_unread_count(db_session: AsyncSession) -> None:
    session = db_session
    user = await _user(session)
    ids = await _seed(session)

    before = (await unread_count(session, user))["count"]
    assert before >= 1

    updated = await update_alert(
        ids["alert"], AcknowledgeAlertRequest(status="acknowledged"), session, user
    )
    assert updated.status == "acknowledged"
    assert updated.acknowledged_at is not None

    after = (await unread_count(session, user))["count"]
    assert after == before - 1


async def test_briefing_latest_for_persona(db_session: AsyncSession) -> None:
    session = db_session
    user = await _user(session, role="executive")
    ids = await _seed(session)

    listed = await list_briefings(session, user, cursor=None, limit=None, persona="executive")
    assert ids["briefing"] in {b.id for b in listed.items}

    latest = await latest_briefing(session, user, persona=None)  # defaults to the caller's role
    assert latest.persona == "executive"
    assert latest.id == ids["briefing"]
