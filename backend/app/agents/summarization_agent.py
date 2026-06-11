"""``summarization_agent`` — daily persona briefings (§4.3).

Graph (§4.3)::

    START -> gather_window ─(docs>0)─> cluster -> summarize_sections -> compose_briefing -> END
                          └(docs==0, quiet day)──────────────────────> compose_briefing

- ``gather_window`` (no LLM): documents (``status='processed'`` in the window) with
  their mean chunk-embedding, plus the events and trends touched in the window. Zero
  documents -> a "quiet day" briefing (the cron never silently skips).
- ``cluster`` (gpt-5-mini labels only): :func:`~app.agents.briefing_clustering.cluster_documents`
  groups documents into stories (no LLM), then one ``ClusterLabel`` call names each.
- ``summarize_sections`` (gpt-5-mini): one ``SectionSummary`` per cluster, bullets tagged
  with their source ``document_id``s (validated against the window).
- ``compose_briefing`` (gpt-5): three persona compositions (analyst / product_manager /
  executive) sharing the same sections; upserts one ``briefings`` row per persona +
  ``citations`` linking each briefing to its source documents.

**Plan reconciliation (§4.3, P4).** §4.3's agglomerative clustering is implemented as
single-linkage connected components at cosine 0.82 (see ``briefing_clustering``), and
the per-document mean embedding is computed with pgvector ``AVG(embedding)`` so no raw
vector ever round-trips through Python. A persona compose failure is all-or-nothing per
persona; a quiet/empty window still ships a (deterministic) briefing for all personas.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime
from typing import TYPE_CHECKING, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from sqlalchemy import delete, select, text

from app.agents.briefing_clustering import cluster_documents
from app.agents.graph_utils import node_handler
from app.agents.prompts import briefing as prompts
from app.agents.types import NodeError
from app.core.logging import get_logger
from app.llm.models import ModelRole
from app.llm.provider import LLMCallContext
from app.models.briefing import Briefing
from app.models.citation import Citation
from app.schemas.briefing import BriefingComposition, ClusterLabel, SectionSummary

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

logger = get_logger(__name__)

AGENT_NAME = "summarization_agent"

PERSONAS = ("analyst", "product_manager", "executive")
LABEL_MAX_TOKENS = 600
SECTION_MAX_TOKENS = 2000
COMPOSE_MAX_TOKENS = 4000
MINI_REASONING_EFFORT = "low"
COMPOSE_REASONING_EFFORT = "low"


class _Cluster(TypedDict):
    document_ids: list[str]
    headline: str
    dominant_topic: str
    is_other: bool


class _Section(TypedDict):
    headline: str
    bullets: list[dict[str, Any]]  # {text, source_document_ids}


class BriefingState(TypedDict, total=False):
    briefing_date: str
    window_start: str
    window_end: str
    trace_id: str
    documents: dict[str, dict[str, str]]  # id -> {title, summary}
    doc_embeddings: dict[str, list[float]]
    event_count: int
    trend_count: int
    clusters: list[_Cluster]
    sections: list[_Section]
    quiet: bool
    briefing_ids: list[str]
    errors: list[NodeError]


def _ctx(state: BriefingState, node: str) -> LLMCallContext:
    return LLMCallContext(trace_id=str(state["trace_id"]), agent=AGENT_NAME, node=node)


def _parse_vec(text_vec: str) -> list[float]:
    """Parse a pgvector ``[f1,f2,...]`` text literal into a float list."""
    inner = text_vec.strip().lstrip("[").rstrip("]")
    return [float(x) for x in inner.split(",")] if inner else []


async def _gather_window_impl(
    provider: Any, session: AsyncSession, state: BriefingState
) -> dict[str, Any]:
    """Load window documents (+ mean embedding), events, and trends (§4.3)."""
    # Bind real datetimes (asyncpg infers the timestamptz param type from them; an ISO
    # string would be rejected for a timestamptz comparison).
    ws = datetime.fromisoformat(state["window_start"])
    we = datetime.fromisoformat(state["window_end"])
    params = {"ws": ws, "we": we}

    doc_rows = (
        await session.execute(
            text(
                "SELECT id::text, title, COALESCE(summary, '') FROM documents "
                "WHERE status = 'processed' AND published_at >= :ws AND published_at < :we"
            ),
            params,
        )
    ).all()
    documents = {r[0]: {"title": r[1], "summary": r[2]} for r in doc_rows}

    emb_rows = (
        await session.execute(
            text(
                "SELECT dc.document_id::text, AVG(dc.embedding)::text "
                "FROM document_chunks dc JOIN documents d ON dc.document_id = d.id "
                "WHERE d.status = 'processed' AND d.published_at >= :ws AND d.published_at < :we "
                "AND dc.embedding IS NOT NULL "
                "GROUP BY dc.document_id"
            ),
            params,
        )
    ).all()
    doc_embeddings = {r[0]: _parse_vec(r[1]) for r in emb_rows}

    event_count = (
        await session.execute(
            text(
                "SELECT count(*) FROM events e JOIN documents d ON e.document_id = d.id "
                "WHERE d.published_at >= :ws AND d.published_at < :we"
            ),
            params,
        )
    ).scalar_one()
    trend_count = (
        await session.execute(
            text(
                "SELECT count(*) FROM trends "
                "WHERE last_evaluated_at >= :ws AND last_evaluated_at < :we"
            ),
            params,
        )
    ).scalar_one()

    return {
        "documents": documents,
        "doc_embeddings": doc_embeddings,
        "event_count": int(event_count),
        "trend_count": int(trend_count),
        "quiet": len(doc_embeddings) == 0,
    }


async def _cluster_impl(
    provider: Any, session: AsyncSession, state: BriefingState
) -> dict[str, Any]:
    """Cluster documents (no LLM) then label each cluster with gpt-5-mini (§4.3)."""
    documents = state.get("documents", {})
    embeddings = state.get("doc_embeddings", {})
    items = [(uuid.UUID(doc_id), vec) for doc_id, vec in embeddings.items()]
    raw_clusters = cluster_documents(items)

    clusters: list[_Cluster] = []
    for rc in raw_clusters:
        doc_ids = [str(d) for d in rc.document_ids]
        titles = "\n".join(f"- {documents.get(d, {}).get('title', d)}" for d in doc_ids)
        label = await provider.complete_structured(
            role=ModelRole.SUMMARIZATION,
            system=prompts.CLUSTER_LABEL_SYSTEM,
            prompt=prompts.build_cluster_label_prompt(titles),
            schema=ClusterLabel,
            ctx=_ctx(state, "cluster"),
            max_tokens=LABEL_MAX_TOKENS,
            reasoning_effort=MINI_REASONING_EFFORT,
        )
        headline = "Other notable items" if rc.is_other else label.headline
        clusters.append(
            _Cluster(
                document_ids=doc_ids,
                headline=headline,
                dominant_topic=label.dominant_topic,
                is_other=rc.is_other,
            )
        )
    return {"clusters": clusters}


async def _summarize_sections_impl(
    provider: Any, session: AsyncSession, state: BriefingState
) -> dict[str, Any]:
    """One gpt-5-mini SectionSummary per cluster, bullets tagged with source docs (§4.3)."""
    documents = state.get("documents", {})
    valid_ids = set(documents)
    sections: list[_Section] = []
    for cluster in state.get("clusters", []):
        doc_block = "\n".join(
            f'[document_id: {d}] "{documents.get(d, {}).get("title", "")}": '
            f"{documents.get(d, {}).get('summary', '')}"
            for d in cluster["document_ids"]
        )
        summary: SectionSummary = await provider.complete_structured(
            role=ModelRole.SUMMARIZATION,
            system=prompts.SECTION_SUMMARY_SYSTEM,
            prompt=prompts.build_section_summary_prompt(cluster["headline"], doc_block),
            schema=SectionSummary,
            ctx=_ctx(state, "summarize_sections"),
            max_tokens=SECTION_MAX_TOKENS,
            reasoning_effort=MINI_REASONING_EFFORT,
        )
        bullets = [
            {
                "text": b.text,
                "source_document_ids": [d for d in b.source_document_ids if d in valid_ids],
            }
            for b in summary.bullets
        ]
        sections.append(_Section(headline=summary.headline, bullets=bullets))
    return {"sections": sections}


def _render_sections_block(sections: list[_Section]) -> str:
    blocks: list[str] = []
    for s in sections:
        lines = [f"## {s['headline']}"]
        lines += [f"- {b['text']}" for b in s["bullets"]]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) if blocks else "(no stories)"


def _cited_document_ids(sections: list[_Section]) -> list[uuid.UUID]:
    seen: list[uuid.UUID] = []
    seen_set: set[str] = set()
    for s in sections:
        for b in s["bullets"]:
            for d in b["source_document_ids"]:
                if d not in seen_set:
                    seen_set.add(d)
                    seen.append(uuid.UUID(d))
    return seen


async def _upsert_briefing(
    session: AsyncSession,
    *,
    briefing_date: date,
    persona: str,
    title: str,
    body_markdown: str,
    stats: dict[str, Any],
    trace_id: uuid.UUID,
    cited_docs: list[uuid.UUID],
) -> str:
    """Upsert one persona briefing + replace its document citations."""
    existing = (
        await session.execute(
            select(Briefing).where(
                Briefing.briefing_date == briefing_date, Briefing.persona == persona
            )
        )
    ).scalar_one_or_none()
    if existing is not None:
        existing.title = title
        existing.body_markdown = body_markdown
        existing.stats = stats
        existing.trace_id = trace_id
        briefing = existing
        await session.execute(delete(Citation).where(Citation.briefing_id == existing.id))
    else:
        briefing = Briefing(
            briefing_date=briefing_date,
            persona=persona,
            title=title,
            body_markdown=body_markdown,
            stats=stats,
            trace_id=trace_id,
        )
        session.add(briefing)
    await session.flush()

    for marker, doc_id in enumerate(cited_docs, start=1):
        session.add(
            Citation(
                briefing_id=briefing.id, document_id=doc_id, chunk_id=None, marker=marker, quote=""
            )
        )
    await session.flush()
    return str(briefing.id)


async def _compose_briefing_impl(
    provider: Any, session: AsyncSession, state: BriefingState
) -> dict[str, Any]:
    """Compose + persist one briefing per persona (gpt-5); quiet days ship a stub (§4.3)."""
    briefing_date = date.fromisoformat(state["briefing_date"])
    trace_id = uuid.UUID(str(state["trace_id"]))
    sections = state.get("sections", [])
    quiet = bool(state.get("quiet"))
    stats = {
        "documentCount": len(state.get("documents", {})),
        "eventCount": state.get("event_count", 0),
        "trendCount": state.get("trend_count", 0),
        "clusterCount": len(state.get("clusters", [])),
        "sectionCount": len(sections),
        "quiet": quiet,
    }
    cited_docs = _cited_document_ids(sections)
    sections_block = _render_sections_block(sections)

    briefing_ids: list[str] = []
    for persona in PERSONAS:
        if quiet:
            title = f"Daily intelligence briefing — {state['briefing_date']} (quiet day)"
            body = (
                f"# {title}\n\nNo new processed documents in the briefing window "
                f"({state['window_start']} – {state['window_end']}). Nothing to report."
            )
        else:
            comp: BriefingComposition = await provider.complete_structured(
                role=ModelRole.SYNTHESIS,  # gpt-5
                system="You compose a daily banking & fintech intelligence briefing.",
                prompt=prompts.build_compose_prompt(
                    persona=persona,
                    briefing_date=state["briefing_date"],
                    sections_block=sections_block,
                ),
                schema=BriefingComposition,
                ctx=_ctx(state, "compose_briefing"),
                max_tokens=COMPOSE_MAX_TOKENS,
                reasoning_effort=COMPOSE_REASONING_EFFORT,
            )
            title = comp.headline.strip() or f"Daily briefing — {state['briefing_date']}"
            body = comp.body_markdown
        briefing_ids.append(
            await _upsert_briefing(
                session,
                briefing_date=briefing_date,
                persona=persona,
                title=title[:300],
                body_markdown=body,
                stats=stats,
                trace_id=trace_id,
                cited_docs=cited_docs,
            )
        )

    logger.info("summarization_agent.composed", count=len(briefing_ids), quiet=quiet)
    return {"briefing_ids": briefing_ids}


def _route_after_gather(state: BriefingState) -> str:
    """Quiet window skips clustering/summarizing and composes a stub directly (§4.3)."""
    return "compose_briefing" if state.get("quiet") else "cluster"


def build_summarization_graph(provider: Any, session: AsyncSession) -> Any:
    """Build & compile the summarization_agent graph (§4.3). Stateless."""

    def _wrap(node: str, impl: Any) -> Any:
        wrapped = node_handler(AGENT_NAME, node)(impl)

        async def outer(state: BriefingState) -> dict[str, Any]:
            return await wrapped(provider, session, state)  # type: ignore[no-any-return]

        return outer

    graph: Any = StateGraph(BriefingState)
    graph.add_node("gather_window", _wrap("gather_window", _gather_window_impl))
    graph.add_node("cluster", _wrap("cluster", _cluster_impl))
    graph.add_node("summarize_sections", _wrap("summarize_sections", _summarize_sections_impl))
    graph.add_node("compose_briefing", _wrap("compose_briefing", _compose_briefing_impl))

    graph.add_edge(START, "gather_window")
    graph.add_conditional_edges(
        "gather_window",
        _route_after_gather,
        {"cluster": "cluster", "compose_briefing": "compose_briefing"},
    )
    graph.add_edge("cluster", "summarize_sections")
    graph.add_edge("summarize_sections", "compose_briefing")
    graph.add_edge("compose_briefing", END)
    return graph.compile()


async def run_briefing(
    provider: Any,
    session: AsyncSession,
    *,
    briefing_date: date | str | None = None,
    window_start: datetime | str,
    window_end: datetime | str,
    trace_id: str | None = None,
) -> dict[str, Any]:
    """Compose the persona briefings for a window; return ``{briefing_ids, quiet}``.

    The caller owns the transaction boundary (the worker/admin commits after).
    ``briefing_date`` defaults to the window-end date.
    """
    we = window_end if isinstance(window_end, datetime) else datetime.fromisoformat(str(window_end))
    if briefing_date is None:
        briefing_date = we.date()
    bd = briefing_date if isinstance(briefing_date, str) else briefing_date.isoformat()
    ws_str = window_start if isinstance(window_start, str) else window_start.isoformat()
    we_str = window_end if isinstance(window_end, str) else window_end.isoformat()

    graph = build_summarization_graph(provider, session)
    initial: BriefingState = {
        "briefing_date": bd,
        "window_start": ws_str,
        "window_end": we_str,
        "trace_id": trace_id or str(uuid.uuid4()),
        "errors": [],
    }
    final = await graph.ainvoke(initial)
    return {"briefing_ids": final.get("briefing_ids", []), "quiet": bool(final.get("quiet"))}


__all__ = [
    "AGENT_NAME",
    "PERSONAS",
    "BriefingState",
    "build_summarization_graph",
    "run_briefing",
]
