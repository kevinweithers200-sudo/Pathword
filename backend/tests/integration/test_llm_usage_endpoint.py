"""Integration test for the admin LLM cost rollup (§7.8.4 / FR-34).

Seeds ``llm_calls`` across agents/models/days (one row outside the window) and
drives the ``admin.llm_usage`` handler directly against the transactional
``db_session``, asserting the window totals + the by-agent / by-model / by-day
rollups and the window exclusion.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from decimal import Decimal

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.routers.admin import llm_usage
from app.models.llm_call import LLMCall
from app.models.user import User

pytestmark = pytest.mark.integration

_FROM = datetime(2026, 6, 1, tzinfo=UTC)
_TO = datetime(2026, 6, 30, tzinfo=UTC)


async def _admin(session: AsyncSession) -> User:
    u = User(
        email=f"cost-{uuid.uuid4()}@pathword.test",
        password_hash="x",
        full_name="Cost Admin",
        role="admin",
        is_active=True,
    )
    session.add(u)
    await session.flush()
    return u


def _call(
    agent: str, model: str, prompt: int, completion: int, cost: str, day: datetime
) -> LLMCall:
    return LLMCall(
        trace_id=uuid.uuid4(),
        agent=agent,
        node="n",
        model=model,
        prompt_tokens=prompt,
        completion_tokens=completion,
        cost_usd=Decimal(cost),
        latency_ms=10,
        created_at=day,
    )


async def test_llm_usage_rollup(db_session: AsyncSession) -> None:
    session = db_session
    admin = await _admin(session)

    session.add_all(
        [
            _call(
                "ingestion_pipeline",
                "gpt-5-mini",
                100,
                20,
                "0.100000",
                datetime(2026, 6, 10, tzinfo=UTC),
            ),
            _call(
                "ingestion_pipeline",
                "text-embedding-3-small",
                50,
                0,
                "0.010000",
                datetime(2026, 6, 10, tzinfo=UTC),
            ),
            _call(
                "research_agent", "gpt-5", 200, 40, "0.500000", datetime(2026, 6, 11, tzinfo=UTC)
            ),
            # Outside the [_FROM, _TO] window — must be excluded.
            _call(
                "research_agent", "gpt-5", 999, 999, "99.000000", datetime(2026, 1, 1, tzinfo=UTC)
            ),
        ]
    )
    await session.flush()

    usage = await llm_usage(session, from_=_FROM, to=_TO, _admin=admin)

    # Window totals exclude the January row.
    assert usage.totals.calls == 3
    assert usage.totals.prompt_tokens == 350
    assert usage.totals.completion_tokens == 60
    assert usage.totals.cost_usd == pytest.approx(0.61)

    # by_agent, ordered by spend desc: research_agent (0.50) before ingestion_pipeline (0.11).
    agents = {a.agent: a for a in usage.by_agent}
    assert [a.agent for a in usage.by_agent][:2] == ["research_agent", "ingestion_pipeline"]
    assert agents["ingestion_pipeline"].calls == 2
    assert agents["ingestion_pipeline"].cost_usd == pytest.approx(0.11)
    assert agents["research_agent"].cost_usd == pytest.approx(0.50)
    assert "x" not in agents  # the out-of-window row's agent is absent

    # by_model covers the three seeded models.
    models = {m.model for m in usage.by_model}
    assert {"gpt-5", "gpt-5-mini", "text-embedding-3-small"} <= models

    # by_day ascending, only the two in-window days.
    days = [d.day for d in usage.by_day]
    assert days == ["2026-06-10", "2026-06-11"]


async def test_llm_usage_empty_window(db_session: AsyncSession) -> None:
    session = db_session
    admin = await _admin(session)
    # A window with no calls returns zeroed totals (coalesced sums) and empty rollups.
    usage = await llm_usage(
        session,
        from_=datetime(2020, 1, 1, tzinfo=UTC),
        to=datetime(2020, 1, 2, tzinfo=UTC),
        _admin=admin,
    )
    assert usage.totals.calls == 0
    assert usage.totals.cost_usd == pytest.approx(0.0)
    assert usage.by_agent == []
    assert usage.by_day == []
