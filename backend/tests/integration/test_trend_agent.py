"""Integration test for ``trend_agent`` (P4 / §4.5) against ``pathword_test``.

Seeds a tiny synthetic corpus with a KNOWN topic-velocity spike (1 doc/day baseline
for 56 days, then 3 docs/day for the 7-day window), runs the full graph with a
:class:`FakeLLMProvider` driving the ``describe_trend`` label (no OpenAI spend), and
asserts the §4.5 contract end-to-end: exactly one trend is stored for the spiking
topic, with the right z-score / doc_count, the LLM narrative, and the window documents
linked as ``trend_documents`` evidence. The SQL aggregation + upsert are real Postgres.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.trend_agent import run_trend_detection
from app.models.document import Document
from app.models.source import Source
from app.models.topic import DocumentTopic, Topic
from app.models.trend import Trend, TrendDocument
from tests.fakes.fake_provider import FakeLLMProvider

pytestmark = pytest.mark.integration

_RUN_AT = datetime(2026, 6, 11, tzinfo=UTC)


async def _seed_doc(
    session: AsyncSession,
    source_id: uuid.UUID,
    topic_id: uuid.UUID,
    *,
    published_at: datetime,
    i: int,
) -> uuid.UUID:
    """Insert one processed, topic-linked document published at ``published_at``."""
    doc = Document(
        source_id=source_id,
        doc_type="press_release",
        title=f"Embedded finance item {i}",
        url=f"https://mock.pathword.local/trend/{i}",
        published_at=published_at,
        raw_text="Embedded finance platform launch.",
        content_hash=f"{uuid.uuid4().hex}{uuid.uuid4().hex}"[:64],
        language="en",
        status="processed",
        is_synthetic=True,
    )
    session.add(doc)
    await session.flush()
    session.add(DocumentTopic(document_id=doc.id, topic_id=topic_id, confidence=0.9))
    await session.flush()
    return doc.id


async def test_trend_agent_detects_and_stores_one_topic_spike(db_session: AsyncSession) -> None:
    """A 1/day → 3/day topic spike yields exactly one stored trend with evidence."""
    source = Source(name=f"trend-src-{uuid.uuid4()}", source_type="mock", source_key="mock")
    session = db_session
    session.add(source)
    await session.flush()

    topic = Topic(
        name=f"Embedded Finance {uuid.uuid4().hex[:6]}", slug=f"ef-{uuid.uuid4().hex[:6]}"
    )
    session.add(topic)
    await session.flush()

    # Baseline: 1 doc/day for the 56 days before the window (k = 8..63 days before run_at).
    i = 0
    for k in range(8, 64):
        await _seed_doc(session, source.id, topic.id, published_at=_RUN_AT - timedelta(days=k), i=i)
        i += 1
    # Window: 3 docs/day for the 7-day window (k = 1..7 days before run_at) -> 21 docs.
    window_ids: list[uuid.UUID] = []
    for k in range(1, 8):
        for _ in range(3):
            window_ids.append(
                await _seed_doc(
                    session, source.id, topic.id, published_at=_RUN_AT - timedelta(days=k), i=i
                )
            )
            i += 1

    fake = FakeLLMProvider(
        structured={
            "trend_agent::describe_trend": {
                "name": "Embedded-finance launch surge",
                "narrative": "A cluster of embedded-finance platform launches drove a sharp "
                "rise in coverage over the past week.",
                "direction": "accelerating",
            }
        },
    )

    result = await run_trend_detection(fake, session, run_at=_RUN_AT)

    assert result["detections"] == 1, result
    assert len(result["stored_trend_ids"]) == 1

    trend = (await session.execute(select(Trend).where(Trend.topic_id == topic.id))).scalar_one()
    assert trend.competitor_id is None
    assert trend.doc_count == 21
    assert float(trend.z_score) == pytest.approx(4.0, abs=0.01)  # (3.0 - 1.0) / 0.5
    assert trend.status == "active"  # direction "accelerating" -> active
    assert trend.title == "Embedded-finance launch surge"
    assert "embedded-finance" in trend.description.lower()
    assert trend.window_end == _RUN_AT.date()

    # All 21 window documents are linked as evidence (deduped by the unique constraint).
    link_count = (
        await session.execute(
            select(func.count())
            .select_from(TrendDocument)
            .where(TrendDocument.trend_id == trend.id)
        )
    ).scalar_one()
    assert link_count == 21
    linked = {
        r[0]
        for r in (
            await session.execute(
                select(TrendDocument.document_id).where(TrendDocument.trend_id == trend.id)
            )
        ).all()
    }
    assert linked == set(window_ids)


async def test_trend_agent_no_spike_stores_nothing(db_session: AsyncSession) -> None:
    """A flat 1/day series (window == baseline) detects and stores no trend."""
    session = db_session
    source = Source(name=f"trend-src-{uuid.uuid4()}", source_type="mock", source_key="mock")
    session.add(source)
    await session.flush()
    topic = Topic(name=f"Lending {uuid.uuid4().hex[:6]}", slug=f"l-{uuid.uuid4().hex[:6]}")
    session.add(topic)
    await session.flush()

    for k in range(1, 64):  # 1 doc/day across the whole span -> flat velocity
        await _seed_doc(session, source.id, topic.id, published_at=_RUN_AT - timedelta(days=k), i=k)

    fake = FakeLLMProvider(structured={"trend_agent::describe_trend": {}})
    result = await run_trend_detection(fake, session, run_at=_RUN_AT)
    assert result["detections"] == 0
    assert result["stored_trend_ids"] == []
    stored = (
        await session.execute(
            select(func.count()).select_from(Trend).where(Trend.topic_id == topic.id)
        )
    ).scalar_one()
    assert stored == 0
