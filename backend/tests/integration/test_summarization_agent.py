"""Integration test for ``summarization_agent`` (P4 / §4.3) against ``pathword_test``.

Seeds a window of processed documents (with chunk embeddings), drives the graph with a
:class:`FakeLLMProvider` (canned cluster labels / section summaries / persona
compositions), and asserts the §4.3 contract: one ``briefings`` row per persona with a
body + stats, citations to the cited source documents, and a deterministic "quiet day"
briefing when the window is empty. Clustering + the AVG-embedding SQL run for real.
"""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.summarization_agent import PERSONAS, run_briefing
from app.llm.models import ModelRole
from app.llm.provider import LLMCallContext
from app.models.briefing import Briefing
from app.models.citation import Citation
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.source import Source
from tests.fakes.fake_provider import FakeLLMProvider

pytestmark = pytest.mark.integration

_WS = datetime(2026, 6, 1, tzinfo=UTC)
_WE = datetime(2026, 6, 12, tzinfo=UTC)
_BDATE = date(2026, 6, 11)


async def _seed_doc(
    session: AsyncSession, source_id: uuid.UUID, *, title: str, text: str, day: int
) -> uuid.UUID:
    fake = FakeLLMProvider()
    doc = Document(
        source_id=source_id,
        doc_type="press_release",
        title=title,
        url=f"https://mock.pathword.local/brief/{uuid.uuid4().hex}",
        published_at=datetime(2026, 6, day, tzinfo=UTC),
        raw_text=text,
        content_hash=f"{uuid.uuid4().hex}{uuid.uuid4().hex}"[:64],
        language="en",
        status="processed",
        summary=f"Summary: {title}",
        is_synthetic=True,
    )
    session.add(doc)
    await session.flush()
    ctx = LLMCallContext(trace_id=str(uuid.uuid4()), agent="summarization_agent", node="seed")
    vec = (await fake.embed(texts=[text], ctx=ctx, role=ModelRole.EMBEDDING))[0]
    session.add(
        DocumentChunk(
            document_id=doc.id,
            chunk_index=0,
            text=text,
            token_count=len(text.split()),
            embedding=vec,
            section_path="Body",
        )
    )
    await session.flush()
    return doc.id


def _fake(cited_doc_id: uuid.UUID) -> FakeLLMProvider:
    return FakeLLMProvider(
        structured={
            "summarization_agent::cluster": {
                "headline": "Embedded finance moves",
                "dominant_topic": "Embedded Finance",
            },
            "summarization_agent::summarize_sections": {
                "headline": "Embedded finance",
                "bullets": [
                    {
                        "text": "A competitor expanded its embedded-finance platform.",
                        "source_document_ids": [str(cited_doc_id)],
                    }
                ],
            },
            "summarization_agent::compose_briefing": {
                "headline": "Daily intelligence briefing",
                "body_markdown": "## Embedded finance\n- A competitor expanded its platform.",
            },
        }
    )


async def test_summarization_agent_composes_three_persona_briefings(
    db_session: AsyncSession,
) -> None:
    """A window of docs yields one briefing per persona, with stats and citations."""
    session = db_session
    source = Source(name=f"brief-src-{uuid.uuid4()}", source_type="mock", source_key="mock")
    session.add(source)
    await session.flush()
    d1 = await _seed_doc(
        session,
        source.id,
        title="Stripe expands embedded lending",
        text="Stripe embedded lending platform expansion.",
        day=5,
    )
    await _seed_doc(
        session,
        source.id,
        title="Adyen launches payments API",
        text="Adyen new payments API for marketplaces.",
        day=6,
    )

    result = await run_briefing(
        _fake(d1), session, briefing_date=_BDATE, window_start=_WS, window_end=_WE
    )

    assert result["quiet"] is False
    assert len(result["briefing_ids"]) == 3

    briefings = (
        (await session.execute(select(Briefing).where(Briefing.briefing_date == _BDATE)))
        .scalars()
        .all()
    )
    assert {b.persona for b in briefings} == set(PERSONAS)
    for b in briefings:
        assert b.body_markdown.strip()
        assert b.stats["documentCount"] == 2
        assert b.stats["clusterCount"] >= 1
        assert b.stats["quiet"] is False

    # Each briefing cites the source document referenced by the section bullets.
    cite_count = (
        await session.execute(
            select(func.count())
            .select_from(Citation)
            .where(Citation.briefing_id.in_([b.id for b in briefings]))
        )
    ).scalar_one()
    assert cite_count >= 3  # >=1 per persona briefing
    a_briefing = next(b for b in briefings if b.persona == "analyst")
    cited = (
        (
            await session.execute(
                select(Citation.document_id).where(Citation.briefing_id == a_briefing.id)
            )
        )
        .scalars()
        .all()
    )
    assert d1 in cited


async def test_summarization_agent_quiet_day(db_session: AsyncSession) -> None:
    """An empty window still ships a deterministic quiet-day briefing per persona."""
    session = db_session
    result = await run_briefing(
        FakeLLMProvider(), session, briefing_date=_BDATE, window_start=_WS, window_end=_WE
    )
    assert result["quiet"] is True
    assert len(result["briefing_ids"]) == 3

    briefings = (
        (await session.execute(select(Briefing).where(Briefing.briefing_date == _BDATE)))
        .scalars()
        .all()
    )
    assert len(briefings) == 3
    for b in briefings:
        assert "quiet day" in b.title.lower()
        assert b.stats["quiet"] is True
    cite_count = (
        await session.execute(
            select(func.count())
            .select_from(Citation)
            .where(Citation.briefing_id.in_([b.id for b in briefings]))
        )
    ).scalar_one()
    assert cite_count == 0
