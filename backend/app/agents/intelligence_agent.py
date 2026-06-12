"""``intelligence_agent`` — strategic impact assessment for one event (§4.4).

Graph (§4.4)::

    START -> gather_context ──(already assessed)──> END (no-op)
                  │
                  └─> assess_impact -> recommend -> store_insight -> END

- ``gather_context`` (no LLM): idempotency guard (an ``insights`` row already
  referencing this ``event_id`` -> no-op), then loads the event + competitor + the
  competitor's trailing-90-day events and runs hybrid retrieval on the event title +
  summary for the top context chunks.
- ``assess_impact`` (gpt-5): structured :class:`~app.schemas.intelligence.ImpactAssessment`
  grounded in the context (every rationale claim cites chunk_ids / event_ids).
- ``recommend`` (gpt-5): structured :class:`~app.schemas.intelligence.RecommendationSet`
  (3-5 grounded, role-owned actions) following from the assessment.
- ``store_insight`` (no LLM): one transaction — the ``insights`` row (assessment +
  recommendations in ``payload``, a rendered ``body_markdown``) + ``citations`` rows
  for every VALID cited chunk. All-or-nothing: a terminal assess/recommend failure
  propagates (the ARQ caller retries); no partial insight is ever written.

**Plan reconciliation (§4.4, P4).** §4.4 retrieves "filtered to the event's topics";
following the P3.8 §6.3.4 finding that hard topic pre-filters starve retrieval, this
node retrieves on the event title+summary WITHOUT a topic pre-filter (the event text is
specific enough), so a relevant chunk is never excluded. Cited chunk ids the model
returns are VALIDATED against the actually-retrieved context before becoming citations,
so a hallucinated id can never persist.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from sqlalchemy import select

from app.agents.graph_utils import node_handler, retry_with_backoff
from app.agents.prompts import intelligence as prompts
from app.agents.types import NodeError
from app.core.logging import get_logger
from app.llm.models import ModelRole
from app.llm.provider import LLMCallContext
from app.models.citation import Citation
from app.models.competitor import Competitor
from app.models.document import Document
from app.models.event import Event
from app.models.insight import Insight
from app.models.topic import Topic
from app.models.trend import Trend, TrendDocument
from app.rag.retrieval import RetrievalCandidate, embed_and_search
from app.schemas.intelligence import ImpactAssessment, RecommendationSet

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

logger = get_logger(__name__)

AGENT_NAME = "intelligence_agent"

#: §4.4 auto-trigger rule: qualifying event types (also gated on confidence >= 0.7).
QUALIFYING_EVENT_TYPES = frozenset(
    {
        "acquisition",
        "charter_approval",
        "product_launch",
        "partnership",
        "ai_announcement",
        "regulatory_action",
    }
)
QUALIFYING_MIN_CONFIDENCE = 0.7

#: Context retrieval: top-N chunks on the event title+summary (§4.4 "top 12").
CONTEXT_TOP_K = 12
#: Related-event lookback window (§4.4 "trailing 90 days").
RELATED_EVENTS_DAYS = 90
ASSESS_MAX_TOKENS = 4000
RECOMMEND_MAX_TOKENS = 3000
#: gpt-5 reasoning budget — strategic synthesis needs real reasoning but stays bounded.
ASSESS_REASONING_EFFORT = "low"


class _EventCtx(TypedDict):
    id: str
    title: str
    summary: str
    event_type: str
    competitor_id: str | None
    event_date: str | None


class ImpactState(TypedDict, total=False):
    event_id: str
    trace_id: str
    focus: str | None
    event: _EventCtx
    competitor_name: str | None
    related_events: list[dict[str, str]]
    context_chunks: list[RetrievalCandidate]
    assessment: ImpactAssessment
    recommendations: RecommendationSet
    insight_id: str | None
    already_assessed: bool
    errors: list[NodeError]


def _ctx(state: ImpactState, node: str) -> LLMCallContext:
    return LLMCallContext(trace_id=str(state["trace_id"]), agent=AGENT_NAME, node=node)


def _render_context_chunks(chunks: list[RetrievalCandidate]) -> str:
    lines: list[str] = []
    for c in chunks:
        date = c.published_at.date().isoformat() if c.published_at else "?"
        lines.append(f'[chunk_id: {c.chunk_id}] "{c.title}" ({date}): {c.text}')
    return "\n\n".join(lines) if lines else "(no chunks)"


def _render_related_events(events: list[dict[str, str]]) -> str:
    if not events:
        return "(none)"
    return "\n".join(
        f"[event_id: {e['id']}] {e['event_type']} ({e.get('event_date') or '?'}): {e['summary']}"
        for e in events
    )


async def _gather_context_impl(
    provider: Any, session: AsyncSession, state: ImpactState
) -> dict[str, Any]:
    """Idempotency guard + load event/competitor/related-events + hybrid retrieval."""
    event_id = uuid.UUID(state["event_id"])

    existing = (
        await session.execute(select(Insight.id).where(Insight.event_id == event_id))
    ).first()
    if existing is not None:
        logger.info("intelligence_agent.already_assessed", event_id=str(event_id))
        return {"already_assessed": True}

    event = (await session.execute(select(Event).where(Event.id == event_id))).scalar_one_or_none()
    if event is None:
        raise ValueError(f"intelligence_agent: event {event_id} not found")

    competitor_name: str | None = None
    related: list[dict[str, str]] = []
    if event.competitor_id is not None:
        comp = (
            await session.execute(select(Competitor).where(Competitor.id == event.competitor_id))
        ).scalar_one_or_none()
        competitor_name = comp.name if comp else None

        anchor = event.event_date or datetime.now(UTC).date()
        since = anchor - timedelta(days=RELATED_EVENTS_DAYS)
        rows = (
            await session.execute(
                select(Event)
                .where(Event.competitor_id == event.competitor_id)
                .where(Event.id != event.id)
                .where(Event.event_date.is_not(None))
                .where(Event.event_date >= since)
                .where(Event.event_date <= anchor)
                .order_by(Event.event_date.desc())
                .limit(10)
            )
        ).scalars()
        related = [
            {
                "id": str(e.id),
                "event_type": e.event_type,
                "summary": e.summary,
                "event_date": e.event_date.isoformat() if e.event_date else "",
            }
            for e in rows
        ]

    chunks = await embed_and_search(
        provider,
        session,
        query_text=f"{event.title}. {event.summary}",
        ctx=_ctx(state, "gather_context"),
        fused_k=CONTEXT_TOP_K,
    )

    return {
        "event": _EventCtx(
            id=str(event.id),
            title=event.title,
            summary=event.summary,
            event_type=event.event_type,
            competitor_id=str(event.competitor_id) if event.competitor_id else None,
            event_date=event.event_date.isoformat() if event.event_date else None,
        ),
        "competitor_name": competitor_name,
        "related_events": related,
        "context_chunks": chunks[:CONTEXT_TOP_K],
        "already_assessed": False,
    }


def _event_block(event: _EventCtx, competitor_name: str | None) -> str:
    return prompts._render_event(
        event_type=event["event_type"],
        title=event["title"],
        summary=event["summary"],
        competitor=competitor_name,
        date=event.get("event_date") or "?",
    )


async def _assess_impact_impl(
    provider: Any, session: AsyncSession, state: ImpactState
) -> dict[str, Any]:
    """gpt-5 structured ImpactAssessment grounded in the gathered context (§4.4)."""
    event = state["event"]
    chunks = state.get("context_chunks", [])
    related = state.get("related_events", [])
    comp_name = state.get("competitor_name")
    profile = (
        f"{comp_name}: {len(related)} related events in the trailing {RELATED_EVENTS_DAYS} days."
        if comp_name
        else "(industry-wide event; no single competitor)"
    )
    assessment = await provider.complete_structured(
        role=ModelRole.SYNTHESIS,  # gpt-5
        system=prompts.ASSESS_IMPACT_SYSTEM,
        prompt=prompts.build_assess_prompt(
            event_block=_event_block(event, comp_name),
            competitor_profile=profile,
            related_events=_render_related_events(related),
            context_chunks=_render_context_chunks(chunks),
            focus=state.get("focus"),
        ),
        schema=ImpactAssessment,
        ctx=_ctx(state, "assess_impact"),
        max_tokens=ASSESS_MAX_TOKENS,
        reasoning_effort=ASSESS_REASONING_EFFORT,
    )
    return {"assessment": assessment}


async def _recommend_impl(
    provider: Any, session: AsyncSession, state: ImpactState
) -> dict[str, Any]:
    """gpt-5 structured RecommendationSet (3-5 grounded actions) following the assessment."""
    event = state["event"]
    assessment = state["assessment"]
    chunks = state.get("context_chunks", [])
    assessment_block = (
        f"impact_level={assessment.impact_level}, time_horizon={assessment.time_horizon}, "
        f"pillars={assessment.affected_pillars}, areas={assessment.impact_areas}.\n"
        + "\n".join(f"- {c.claim}" for c in assessment.rationale)
    )
    recs = await provider.complete_structured(
        role=ModelRole.SYNTHESIS,
        system=prompts.RECOMMEND_SYSTEM,
        prompt=prompts.build_recommend_prompt(
            event_block=_event_block(event, state.get("competitor_name")),
            assessment_block=assessment_block,
            context_chunks=_render_context_chunks(chunks),
        ),
        schema=RecommendationSet,
        ctx=_ctx(state, "recommend"),
        max_tokens=RECOMMEND_MAX_TOKENS,
        reasoning_effort=ASSESS_REASONING_EFFORT,
    )
    return {"recommendations": recs}


def _render_body_markdown(
    event: _EventCtx, assessment: ImpactAssessment, recs: RecommendationSet
) -> str:
    lines = [
        f"## Impact assessment: {event['title']}",
        "",
        f"**Impact level:** {assessment.impact_level}  ·  **Horizon:** {assessment.time_horizon}"
        f"  ·  **Confidence:** {assessment.confidence:.0%}",
        f"**Affected:** {', '.join(assessment.affected_pillars) or '—'}",
        f"**Impact areas:** {', '.join(assessment.impact_areas) or '—'}",
        "",
        "### Rationale",
        *[f"- {c.claim}" for c in assessment.rationale],
        "",
        "### Recommendations",
        *[f"- **[{r.owner_role} · {r.urgency}]** {r.action}" for r in recs.recommendations],
    ]
    return "\n".join(lines)


async def _store_insight_impl(
    provider: Any, session: AsyncSession, state: ImpactState
) -> dict[str, Any]:
    """Write the insights row + citations for every VALID cited chunk (§4.4)."""
    event = state["event"]
    assessment = state["assessment"]
    recs = state["recommendations"]
    chunks = state.get("context_chunks", [])
    chunk_by_id = {str(c.chunk_id): c for c in chunks}

    insight = Insight(
        insight_type="impact_assessment",
        title=f"Impact: {event['title']}"[:300],
        body_markdown=_render_body_markdown(event, assessment, recs),
        impact_level=assessment.impact_level,
        confidence=Decimal(str(round(assessment.confidence, 3))),
        competitor_id=uuid.UUID(event["competitor_id"]) if event["competitor_id"] else None,
        event_id=uuid.UUID(event["id"]),
        payload={
            "assessment": assessment.model_dump(),
            "recommendations": recs.model_dump()["recommendations"],
        },
        created_by_agent=AGENT_NAME,
    )
    session.add(insight)
    await session.flush()

    # Collect cited chunk ids (assessment + recommendation rationales), keep only those
    # that were actually retrieved (drop any hallucinated id), dense-number by first use.
    cited: list[str] = []
    seen: set[str] = set()
    claims = list(assessment.rationale) + [r.rationale for r in recs.recommendations]
    for claim in claims:
        for cid in claim.source_chunk_ids:
            if cid in chunk_by_id and cid not in seen:
                seen.add(cid)
                cited.append(cid)

    for marker, cid in enumerate(cited, start=1):
        cand = chunk_by_id[cid]
        session.add(
            Citation(
                insight_id=insight.id,
                document_id=cand.document_id,
                chunk_id=cand.chunk_id,
                marker=marker,
                quote=(cand.text or "")[:200],
            )
        )
    await session.flush()

    logger.info("intelligence_agent.stored", insight_id=str(insight.id), citations=len(cited))
    return {"insight_id": str(insight.id)}


def _route_after_gather(state: ImpactState) -> str:
    """No-op exit when the event is already assessed; otherwise assess it."""
    return END if state.get("already_assessed") else "assess_impact"


def build_intelligence_graph(provider: Any, session: AsyncSession) -> Any:
    """Build & compile the intelligence_agent graph (§4.4). Stateless (no checkpointer)."""

    def _wrap(node: str, impl: Any) -> Any:
        wrapped = node_handler(AGENT_NAME, node)(impl)

        async def outer(state: ImpactState) -> dict[str, Any]:
            return await wrapped(provider, session, state)  # type: ignore[no-any-return]

        return outer

    graph: Any = StateGraph(ImpactState)
    graph.add_node("gather_context", _wrap("gather_context", _gather_context_impl))
    graph.add_node("assess_impact", _wrap("assess_impact", _assess_impact_impl))
    graph.add_node("recommend", _wrap("recommend", _recommend_impl))
    graph.add_node("store_insight", _wrap("store_insight", _store_insight_impl))

    graph.add_edge(START, "gather_context")
    graph.add_conditional_edges(
        "gather_context", _route_after_gather, {"assess_impact": "assess_impact", END: END}
    )
    graph.add_edge("assess_impact", "recommend")
    graph.add_edge("recommend", "store_insight")
    graph.add_edge("store_insight", END)
    return graph.compile()


async def run_intelligence(
    provider: Any,
    session: AsyncSession,
    *,
    event_id: str | uuid.UUID,
    trace_id: str | None = None,
    focus: str | None = None,
) -> dict[str, Any]:
    """Assess one event; return ``{insight_id, already_assessed}``.

    The caller owns the transaction boundary (the worker/admin commits after). When an
    ``insights`` row already references ``event_id`` the run is a no-op success
    (``insight_id`` None, ``already_assessed`` True). ``focus`` is the optional
    ``POST /api/v1/insights`` steer (§7.6.5), surfaced in the assess prompt.
    """
    graph = build_intelligence_graph(provider, session)
    initial: ImpactState = {
        "event_id": str(event_id),
        "trace_id": trace_id or str(uuid.uuid4()),
        "focus": focus,
        "errors": [],
    }
    final = await graph.ainvoke(initial)
    return {
        "insight_id": final.get("insight_id"),
        "already_assessed": bool(final.get("already_assessed")),
    }


# ---------------------------------------------------------------------------
# On-demand TREND assessment (§7.6.5 POST /insights {trendId}).
#
# A self-contained linear pass (NOT the event graph — zero risk to that proven
# path) that reuses the same prompts/schemas/citation rules with a trend-framed
# subject. Each LLM call is wrapped in the shared retry-with-backoff so transient
# provider errors are handled exactly as the event nodes handle them.
# ---------------------------------------------------------------------------


def _render_trend_block(
    trend: Trend, competitor_name: str | None, topic_name: str | None, evidence: list[str]
) -> str:
    subject = competitor_name or topic_name or "the market"
    ev = "\n".join(f"- {e}" for e in evidence) if evidence else "- (no linked evidence documents)"
    return (
        f"TREND ({subject}): {trend.title}\n"
        f"status={trend.status}, z_score={float(trend.z_score):.2f}, "
        f"doc_count={trend.doc_count}, window={trend.window_start} .. {trend.window_end}\n"
        f"{trend.description or ''}\n\n"
        f"EVIDENCE DOCUMENTS (the velocity driving this trend):\n{ev}"
    )


def _render_trend_body_markdown(
    trend: Trend, assessment: ImpactAssessment, recs: RecommendationSet
) -> str:
    lines = [
        f"## Trend impact assessment: {trend.title}",
        "",
        f"**Impact level:** {assessment.impact_level}  ·  **Horizon:** {assessment.time_horizon}"
        f"  ·  **Confidence:** {assessment.confidence:.0%}",
        f"**Affected:** {', '.join(assessment.affected_pillars) or '—'}",
        f"**Impact areas:** {', '.join(assessment.impact_areas) or '—'}",
        "",
        "### Rationale",
        *[f"- {c.claim}" for c in assessment.rationale],
        "",
        "### Recommendations",
        *[f"- **[{r.owner_role} · {r.urgency}]** {r.action}" for r in recs.recommendations],
    ]
    return "\n".join(lines)


async def run_trend_intelligence(
    provider: Any,
    session: AsyncSession,
    *,
    trend_id: str | uuid.UUID,
    trace_id: str | None = None,
    focus: str | None = None,
) -> dict[str, Any]:
    """Assess one trend; return ``{insight_id, already_assessed}`` (§7.6.5 trendId path).

    Idempotent (an insight already referencing ``trend_id`` short-circuits). Loads the
    trend + its competitor/topic + the ``trend_documents`` evidence, retrieves context on
    the trend title/description, runs the same gpt-5 assess→recommend synthesis with a
    trend-framed subject, and stores an ``insight_type='trend_assessment'`` insight keyed
    by ``trend_id`` with validated citations. The caller owns the transaction.
    """
    tid = uuid.UUID(str(trend_id))

    if (await session.execute(select(Insight.id).where(Insight.trend_id == tid))).first():
        logger.info("intelligence_agent.trend_already_assessed", trend_id=str(tid))
        return {"insight_id": None, "already_assessed": True}

    trend = (await session.execute(select(Trend).where(Trend.id == tid))).scalar_one_or_none()
    if trend is None:
        raise ValueError(f"intelligence_agent: trend {tid} not found")

    trace = trace_id or str(uuid.uuid4())

    def _ctx_node(node: str) -> LLMCallContext:
        return LLMCallContext(trace_id=str(trace), agent=AGENT_NAME, node=node)

    competitor_name: str | None = None
    if trend.competitor_id is not None:
        comp = (
            await session.execute(select(Competitor).where(Competitor.id == trend.competitor_id))
        ).scalar_one_or_none()
        competitor_name = comp.name if comp else None
    topic_name: str | None = None
    if trend.topic_id is not None:
        topic = (
            await session.execute(select(Topic).where(Topic.id == trend.topic_id))
        ).scalar_one_or_none()
        topic_name = topic.name if topic else None

    evidence_rows = (
        await session.execute(
            select(Document.title, Document.published_at)
            .join(TrendDocument, TrendDocument.document_id == Document.id)
            .where(TrendDocument.trend_id == tid)
            .order_by(Document.published_at.desc())
            .limit(15)
        )
    ).all()
    evidence = [
        f'"{title}" ({pub.date().isoformat() if pub else "?"})' for title, pub in evidence_rows
    ]

    trend_block = _render_trend_block(trend, competitor_name, topic_name, evidence)
    profile = (
        f"{competitor_name}: trend driver."
        if competitor_name
        else f"Topic-level trend: {topic_name}."
    )

    chunks = await retry_with_backoff(
        lambda: embed_and_search(
            provider,
            session,
            query_text=f"{trend.title}. {trend.description or ''}",
            ctx=_ctx_node("gather_context"),
            fused_k=CONTEXT_TOP_K,
        )
    )

    assessment: ImpactAssessment = await retry_with_backoff(
        lambda: provider.complete_structured(
            role=ModelRole.SYNTHESIS,
            system=prompts.ASSESS_IMPACT_SYSTEM,
            prompt=prompts.build_assess_prompt(
                event_block=trend_block,
                competitor_profile=profile,
                related_events="(see evidence documents above)",
                context_chunks=_render_context_chunks(chunks),
                focus=focus,
                subject_noun="trend",
            ),
            schema=ImpactAssessment,
            ctx=_ctx_node("assess_impact"),
            max_tokens=ASSESS_MAX_TOKENS,
            reasoning_effort=ASSESS_REASONING_EFFORT,
        )
    )

    assessment_block = (
        f"impact_level={assessment.impact_level}, time_horizon={assessment.time_horizon}, "
        f"pillars={assessment.affected_pillars}, areas={assessment.impact_areas}.\n"
        + "\n".join(f"- {c.claim}" for c in assessment.rationale)
    )
    recs: RecommendationSet = await retry_with_backoff(
        lambda: provider.complete_structured(
            role=ModelRole.SYNTHESIS,
            system=prompts.RECOMMEND_SYSTEM,
            prompt=prompts.build_recommend_prompt(
                event_block=trend_block,
                assessment_block=assessment_block,
                context_chunks=_render_context_chunks(chunks),
            ),
            schema=RecommendationSet,
            ctx=_ctx_node("recommend"),
            max_tokens=RECOMMEND_MAX_TOKENS,
            reasoning_effort=ASSESS_REASONING_EFFORT,
        )
    )

    chunk_by_id = {str(c.chunk_id): c for c in chunks}
    insight = Insight(
        # An impact assessment (of a trend); the set ``trend_id`` distinguishes it from
        # the per-event variant. ``impact_assessment`` is the existing enum value — no
        # schema change needed.
        insight_type="impact_assessment",
        title=f"Trend impact: {trend.title}"[:300],
        body_markdown=_render_trend_body_markdown(trend, assessment, recs),
        impact_level=assessment.impact_level,
        confidence=Decimal(str(round(assessment.confidence, 3))),
        competitor_id=trend.competitor_id,
        trend_id=tid,
        payload={
            "assessment": assessment.model_dump(),
            "recommendations": recs.model_dump()["recommendations"],
        },
        created_by_agent=AGENT_NAME,
    )
    session.add(insight)
    await session.flush()

    cited: list[str] = []
    seen: set[str] = set()
    claims = list(assessment.rationale) + [r.rationale for r in recs.recommendations]
    for claim in claims:
        for cid in claim.source_chunk_ids:
            if cid in chunk_by_id and cid not in seen:
                seen.add(cid)
                cited.append(cid)
    for marker, cid in enumerate(cited, start=1):
        cand = chunk_by_id[cid]
        session.add(
            Citation(
                insight_id=insight.id,
                document_id=cand.document_id,
                chunk_id=cand.chunk_id,
                marker=marker,
                quote=(cand.text or "")[:200],
            )
        )
    await session.flush()

    logger.info("intelligence_agent.trend_stored", insight_id=str(insight.id), citations=len(cited))
    return {"insight_id": str(insight.id), "already_assessed": False}


__all__ = [
    "AGENT_NAME",
    "QUALIFYING_EVENT_TYPES",
    "QUALIFYING_MIN_CONFIDENCE",
    "ImpactState",
    "build_intelligence_graph",
    "run_intelligence",
    "run_trend_intelligence",
]
