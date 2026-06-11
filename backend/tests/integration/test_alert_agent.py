"""Integration test for ``alert_agent`` (P4 / §4.6) against ``pathword_test``.

Seeds a user, an enabled alert rule, and a qualifying event, then drives the graph with
a :class:`FakeLLMProvider` severity score. Asserts the §4.6 contract: a matching rule
creates one alert with severity = max(LLM, rule floor); replays dedupe; a non-matching
rule creates nothing; and the rule floor can only escalate.
"""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime
from typing import Any

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.alert_agent import run_alert_evaluation
from app.models.alert import Alert
from app.models.alert_rule import AlertRule
from app.models.competitor import Competitor
from app.models.document import Document
from app.models.event import Event
from app.models.source import Source
from app.models.user import User
from tests.fakes.fake_provider import FakeLLMProvider

pytestmark = pytest.mark.integration


async def _seed_event(
    session: AsyncSession, *, competitor: Competitor, event_type: str
) -> uuid.UUID:
    source = Source(name=f"alert-src-{uuid.uuid4()}", source_type="mock", source_key="mock")
    session.add(source)
    await session.flush()
    doc = Document(
        source_id=source.id,
        competitor_id=competitor.id,
        doc_type="product_launch",
        title="Stripe launches Atlas",
        url=f"https://mock.pathword.local/alert/{uuid.uuid4().hex}",
        published_at=datetime(2026, 6, 1, tzinfo=UTC),
        raw_text="Stripe launched Atlas, a new platform.",
        content_hash=f"{uuid.uuid4().hex}{uuid.uuid4().hex}"[:64],
        language="en",
        status="processed",
        is_synthetic=True,
    )
    session.add(doc)
    await session.flush()
    event = Event(
        document_id=doc.id,
        competitor_id=competitor.id,
        event_type=event_type,
        title="Stripe launches Atlas",
        summary="Stripe launched Atlas, a new embedded-finance platform.",
        event_date=date(2026, 6, 1),
        confidence=0.9,
    )
    session.add(event)
    await session.flush()
    return event.id


async def _seed_rule(
    session: AsyncSession, user_id: uuid.UUID, *, condition: dict[str, Any], min_severity: str
) -> uuid.UUID:
    rule = AlertRule(
        created_by=user_id,
        name=f"rule-{uuid.uuid4().hex[:8]}",
        condition=condition,
        min_severity=min_severity,
        is_enabled=True,
    )
    session.add(rule)
    await session.flush()
    return rule.id


async def _user(session: AsyncSession) -> uuid.UUID:
    u = User(
        email=f"alert-{uuid.uuid4()}@pathword.test",
        password_hash="x",
        full_name="Alert User",
        role="analyst",
        is_active=True,
    )
    session.add(u)
    await session.flush()
    return u.id


def _fake(severity: str) -> FakeLLMProvider:
    return FakeLLMProvider(
        structured={"alert_agent::score_severity": {"severity": severity, "rationale": "Notable."}}
    )


async def test_matching_rule_creates_alert_with_max_severity(db_session: AsyncSession) -> None:
    """A matching rule creates one alert; severity is max(LLM, floor); replays dedupe."""
    session = db_session
    user_id = await _user(session)
    comp = Competitor(name=f"Stripe {uuid.uuid4().hex[:6]}", slug=f"st-{uuid.uuid4().hex[:6]}")
    session.add(comp)
    await session.flush()
    event_id = await _seed_event(session, competitor=comp, event_type="product_launch")
    rule_id = await _seed_rule(
        session,
        user_id,
        condition={"event_types": ["product_launch"], "competitor_ids": [str(comp.id)]},
        min_severity="medium",
    )

    result = await run_alert_evaluation(
        _fake("high"), session, subject_type="event", subject_id=event_id
    )
    assert result["matched"] == 1
    assert len(result["alert_ids"]) == 1

    alert = (
        await session.execute(select(Alert).where(Alert.alert_rule_id == rule_id))
    ).scalar_one()
    assert alert.event_id == event_id
    assert alert.trend_id is None
    assert alert.severity == "high"  # max(high, medium floor)
    assert alert.status == "open"

    # Replay: no duplicate alert (application-layer dedupe).
    second = await run_alert_evaluation(
        _fake("high"), session, subject_type="event", subject_id=event_id
    )
    assert second["matched"] == 1
    assert second["alert_ids"] == []
    total = (
        await session.execute(
            select(func.count()).select_from(Alert).where(Alert.alert_rule_id == rule_id)
        )
    ).scalar_one()
    assert total == 1


async def test_min_severity_floor_escalates(db_session: AsyncSession) -> None:
    """A critical-floor rule produces a critical alert even when the model says low."""
    session = db_session
    user_id = await _user(session)
    comp = Competitor(name=f"Stripe {uuid.uuid4().hex[:6]}", slug=f"st-{uuid.uuid4().hex[:6]}")
    session.add(comp)
    await session.flush()
    event_id = await _seed_event(session, competitor=comp, event_type="acquisition")
    rule_id = await _seed_rule(
        session, user_id, condition={"event_types": ["acquisition"]}, min_severity="critical"
    )

    result = await run_alert_evaluation(
        _fake("low"), session, subject_type="event", subject_id=event_id
    )
    assert len(result["alert_ids"]) == 1
    alert = (
        await session.execute(select(Alert).where(Alert.alert_rule_id == rule_id))
    ).scalar_one()
    assert alert.severity == "critical"  # floor beats the model's "low"


async def test_non_matching_rule_creates_no_alert(db_session: AsyncSession) -> None:
    """A rule whose predicate does not hold matches nothing and creates no alert."""
    session = db_session
    user_id = await _user(session)
    comp = Competitor(name=f"Stripe {uuid.uuid4().hex[:6]}", slug=f"st-{uuid.uuid4().hex[:6]}")
    session.add(comp)
    await session.flush()
    event_id = await _seed_event(session, competitor=comp, event_type="product_launch")
    # Rule targets a DIFFERENT event_type -> no match.
    await _seed_rule(
        session, user_id, condition={"event_types": ["charter_approval"]}, min_severity="high"
    )

    result = await run_alert_evaluation(
        _fake("high"), session, subject_type="event", subject_id=event_id
    )
    assert result["matched"] == 0
    assert result["alert_ids"] == []
