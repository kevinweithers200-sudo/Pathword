"""Integration test for ``intelligence_agent`` (P4 / §4.4) against ``pathword_test``.

Seeds a qualifying event with a retrievable source chunk, drives the graph with a
:class:`FakeLLMProvider` whose canned ImpactAssessment + RecommendationSet cite the
REAL seeded chunk_id, and asserts the §4.4 contract: an ``insights`` row is written
(assessment + recommendations in ``payload``, impact_level, rendered body), with
``citations`` for the cited chunk; a second run is an idempotent no-op. Retrieval is
real Postgres hybrid SQL (the FTS arm surfaces the keyword-matched chunk).
"""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime
from typing import Any

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.intelligence_agent import run_intelligence
from app.llm.models import ModelRole
from app.llm.provider import LLMCallContext
from app.models.citation import Citation
from app.models.competitor import Competitor
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.event import Event
from app.models.insight import Insight
from app.models.source import Source
from tests.fakes.fake_provider import FakeLLMProvider

pytestmark = pytest.mark.integration

_CHUNK_TEXT = (
    "Marqeta launched RiskPilot, a transaction-level fraud detection product, on April 12 2026. "
    "RiskPilot flags suspected card fraud in under fifty milliseconds."
)


async def _seed(session: AsyncSession) -> dict[str, Any]:
    """Seed competitor + source + document + chunk + a qualifying product_launch event."""
    fake = FakeLLMProvider()
    comp = Competitor(name=f"Marqeta {uuid.uuid4().hex[:6]}", slug=f"mq-{uuid.uuid4().hex[:6]}")
    source = Source(name=f"intel-src-{uuid.uuid4()}", source_type="mock", source_key="mock")
    session.add_all([comp, source])
    await session.flush()

    doc = Document(
        source_id=source.id,
        competitor_id=comp.id,
        doc_type="product_launch",
        title="Marqeta Launches RiskPilot Fraud Detection Suite",
        url=f"https://mock.pathword.local/intel/{uuid.uuid4().hex}",
        published_at=datetime(2026, 4, 12, tzinfo=UTC),
        raw_text=_CHUNK_TEXT,
        content_hash=f"{uuid.uuid4().hex}{uuid.uuid4().hex}"[:64],
        language="en",
        status="processed",
        is_synthetic=True,
    )
    session.add(doc)
    await session.flush()

    ctx = LLMCallContext(trace_id=str(uuid.uuid4()), agent="intelligence_agent", node="seed")
    vectors = await fake.embed(texts=[_CHUNK_TEXT], ctx=ctx, role=ModelRole.EMBEDDING)
    chunk = DocumentChunk(
        document_id=doc.id,
        chunk_index=0,
        text=_CHUNK_TEXT,
        token_count=len(_CHUNK_TEXT.split()),
        embedding=vectors[0],
        section_path="Body",
    )
    session.add(chunk)
    await session.flush()

    event = Event(
        document_id=doc.id,
        competitor_id=comp.id,
        event_type="product_launch",
        title="Marqeta launches RiskPilot fraud detection",
        summary="Marqeta launched RiskPilot, a real-time card-fraud detection product.",
        event_date=date(2026, 4, 12),
        confidence=0.9,
    )
    session.add(event)
    await session.flush()
    return {"event_id": event.id, "chunk_id": chunk.id, "competitor_id": comp.id}


def _fake_with_assessment(chunk_id: uuid.UUID) -> FakeLLMProvider:
    cid = str(chunk_id)
    claim = {
        "claim": "RiskPilot raises fraud-detection competitive pressure.",
        "source_chunk_ids": [cid],
        "source_event_ids": [],
    }
    return FakeLLMProvider(
        structured={
            "intelligence_agent::assess_impact": {
                "affected_pillars": ["competitive_intel", "decision_support"],
                "impact_areas": ["fraud detection", "card issuing"],
                "impact_level": "high",
                "time_horizon": "near",
                "confidence": 0.8,
                "rationale": [claim],
            },
            "intelligence_agent::recommend": {
                "recommendations": [
                    {
                        "action": "Brief the fraud product team on RiskPilot.",
                        "owner_role": "product_manager",
                        "urgency": "now",
                        "rationale": claim,
                    },
                    {
                        "action": "Track RiskPilot adoption in Marqeta earnings.",
                        "owner_role": "analyst",
                        "urgency": "quarter",
                        "rationale": claim,
                    },
                    {
                        "action": "Review roadmap gaps vs RiskPilot latency.",
                        "owner_role": "executive",
                        "urgency": "quarter",
                        "rationale": claim,
                    },
                ]
            },
        }
    )


async def test_intelligence_agent_stores_cited_insight(db_session: AsyncSession) -> None:
    """A qualifying event yields a stored insight with assessment, recs, and citations."""
    seeded = await _seed(db_session)
    fake = _fake_with_assessment(seeded["chunk_id"])

    result = await run_intelligence(fake, db_session, event_id=seeded["event_id"])

    assert result["already_assessed"] is False
    assert result["insight_id"] is not None

    insight = (
        await db_session.execute(select(Insight).where(Insight.event_id == seeded["event_id"]))
    ).scalar_one()
    assert insight.insight_type == "impact_assessment"
    assert insight.impact_level == "high"
    assert insight.competitor_id == seeded["competitor_id"]
    assert insight.created_by_agent == "intelligence_agent"
    assert insight.payload["assessment"]["impact_level"] == "high"
    assert len(insight.payload["recommendations"]) == 3
    assert "Recommendations" in insight.body_markdown

    # The cited (and retrieved) chunk became a citation row on the insight.
    citations = (
        (await db_session.execute(select(Citation).where(Citation.insight_id == insight.id)))
        .scalars()
        .all()
    )
    assert len(citations) == 1
    assert citations[0].chunk_id == seeded["chunk_id"]
    assert citations[0].marker == 1


async def test_intelligence_agent_idempotent_noop(db_session: AsyncSession) -> None:
    """A second run for an already-assessed event is a no-op (no duplicate insight)."""
    seeded = await _seed(db_session)
    fake = _fake_with_assessment(seeded["chunk_id"])

    first = await run_intelligence(fake, db_session, event_id=seeded["event_id"])
    assert first["insight_id"] is not None

    second = await run_intelligence(fake, db_session, event_id=seeded["event_id"])
    assert second["already_assessed"] is True
    assert second["insight_id"] is None

    count = (
        await db_session.execute(
            select(func.count()).select_from(Insight).where(Insight.event_id == seeded["event_id"])
        )
    ).scalar_one()
    assert count == 1
