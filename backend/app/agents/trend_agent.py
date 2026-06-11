"""``trend_agent`` — hourly z-score velocity trend detection (§4.5).

Graph (§4.5)::

    START -> aggregate_signals -> detect ──(0 detections)──> END
                                       └──(>0)──> describe_trend -> store -> END

- ``aggregate_signals`` (no LLM): pure SQL daily document counts per **topic** (via
  ``document_topics``) and per **competitor** (via ``documents.competitor_id``) over
  the trailing ``window_days + baseline_days`` days, bucketed by ``published_at``.
- ``detect`` (no LLM): :func:`~app.agents.trend_detection.detect_signals` — z-score of
  the current 7-day daily velocity vs the trailing 8-week baseline (std floored at
  0.5), kept when ``z >= 2.0`` and the window holds ``>= 5`` documents.
- ``describe_trend`` (gpt-5-mini): one structured :class:`~app.schemas.trend.TrendDescription`
  per detection, grounded in the supporting document titles/summaries; a per-detection
  failure falls back to a deterministic template name so ``store`` never blocks.
- ``store`` (no LLM): upserts ``trends`` (dedupe by signal + key + overlapping active
  window) and inserts ``trend_documents`` evidence links.

**Plan reconciliation (§4.5, P4).** §4.5 describes "topic and entity" velocity, but
the ``trends`` table (§5.3) keys a trend on ``topic_id`` OR ``competitor_id`` — there is
no generic entity FK. The implementable, demoable reading is therefore: the "entity"
signal is **competitor** velocity, sourced from ``documents.competitor_id`` (which is
well-populated after the P3.8 backfill and maps 1:1 onto ``trends.competitor_id``).
Velocity for non-competitor extracted entities is a Section 14 future enhancement.
"""

from __future__ import annotations

import uuid
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from sqlalchemy import select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.agents.graph_utils import node_handler
from app.agents.prompts import trend as prompts
from app.agents.trend_detection import (
    BASELINE_DAYS,
    WINDOW_DAYS,
    SignalSeries,
    TrendDetection,
    detect_signals,
)
from app.agents.types import NodeError
from app.core.logging import get_logger
from app.llm.models import ModelRole
from app.llm.provider import LLMCallContext, LLMProviderError
from app.models.competitor import Competitor
from app.models.document import Document
from app.models.topic import Topic
from app.models.trend import Trend, TrendDocument
from app.schemas.trend import TrendDescription

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

logger = get_logger(__name__)

AGENT_NAME = "trend_agent"

# Map the LLM-described direction onto the trend_status enum (emerging|active|fading).
# A fresh detection is never "fading"; that lifecycle state is set on re-evaluation
# when a previously-active trend's velocity decays.
_DIRECTION_TO_STATUS = {"emerging": "emerging", "accelerating": "active", "recurring": "active"}

#: ``max_completion_tokens`` for the describe call — a name + a 2-3 sentence narrative
#: plus the gpt-5-mini reasoning headroom.
DESCRIBE_MAX_TOKENS = 1200
#: gpt-5-mini reasoning budget for the descriptive-labeling call (cheap, not synthesis).
DESCRIBE_REASONING_EFFORT = "low"
#: Cap on supporting documents rendered into the describe prompt (the strongest
#: evidence; keeps the prompt bounded when a window holds dozens of docs).
DESCRIBE_MAX_EVIDENCE_DOCS = 12


class TrendDraft(TypedDict):
    """A detection plus its (LLM or fallback) label, ready for ``store``."""

    detection: TrendDetection
    name: str
    narrative: str
    direction: str


class TrendState(TypedDict, total=False):
    """Typed state threaded through the trend_agent graph (§4.5)."""

    run_at: str  # UTC ISO-8601 — the "as of" instant the window ends at
    trace_id: str
    window_days: int
    baseline_days: int
    signals: list[SignalSeries]
    signal_names: dict[str, str]  # "<signal_type>:<key>" -> display name (for describe)
    detections: list[TrendDetection]
    described: list[TrendDraft]
    stored_trend_ids: list[str]
    errors: list[NodeError]


def _ctx(state: TrendState, node: str) -> LLMCallContext:
    return LLMCallContext(trace_id=str(state["trace_id"]), agent=AGENT_NAME, node=node)


def _parse_run_at(value: str) -> datetime:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def _build_series(
    signal_type: str,
    counts_by_key_day: dict[str, dict[Any, int]],
    window_docs_by_key: dict[str, list[uuid.UUID]],
    *,
    span_start: Any,
    n_days: int,
) -> list[SignalSeries]:
    """Assemble per-signal :class:`SignalSeries` from grouped (key, day)->count rows.

    ``counts_by_key_day[key][day] = n``; ``span_start`` is the oldest day in the span;
    ``n_days = window_days + baseline_days``. The resulting ``daily_counts`` is the
    oldest→newest array the detector slices into baseline + window.
    """
    series: list[SignalSeries] = []
    keys = set(counts_by_key_day) | set(window_docs_by_key)
    for key in keys:
        daily = [0] * n_days
        for day, n in counts_by_key_day.get(key, {}).items():
            idx = (day - span_start).days
            if 0 <= idx < n_days:
                daily[idx] = n
        series.append(
            SignalSeries(
                signal_type=signal_type,
                key=key,
                daily_counts=daily,
                window_document_ids=tuple(window_docs_by_key.get(key, [])),
            )
        )
    return series


async def _aggregate_signals_impl(
    provider: Any, session: AsyncSession, state: TrendState
) -> dict[str, Any]:
    """Pure-SQL daily velocity per topic + per competitor over the trailing span."""
    run_at = _parse_run_at(state["run_at"])
    window_days = state.get("window_days", WINDOW_DAYS)
    baseline_days = state.get("baseline_days", BASELINE_DAYS)
    n_days = window_days + baseline_days
    span_start_dt = run_at - timedelta(days=n_days)
    window_start_dt = run_at - timedelta(days=window_days)
    span_start_date = span_start_dt.date()

    params = {"span_start": span_start_dt, "end": run_at, "window_start": window_start_dt}

    # -- topic daily counts + window doc ids ---------------------------------
    topic_counts: dict[str, dict[Any, int]] = defaultdict(dict)
    rows = await session.execute(
        text(
            "SELECT dt.topic_id::text AS k, (d.published_at AT TIME ZONE 'UTC')::date AS day, "
            "count(DISTINCT d.id) AS n "
            "FROM document_topics dt JOIN documents d ON dt.document_id = d.id "
            "WHERE d.status = 'processed' "
            "AND d.published_at >= :span_start AND d.published_at < :end "
            "GROUP BY dt.topic_id, day"
        ),
        params,
    )
    for k, day, n in rows:
        topic_counts[k][day] = n

    topic_window_docs: dict[str, list[uuid.UUID]] = defaultdict(list)
    rows = await session.execute(
        text(
            "SELECT dt.topic_id::text AS k, d.id AS doc_id "
            "FROM document_topics dt JOIN documents d ON dt.document_id = d.id "
            "WHERE d.status = 'processed' "
            "AND d.published_at >= :window_start AND d.published_at < :end "
            "ORDER BY d.published_at DESC"
        ),
        params,
    )
    for k, doc_id in rows:
        topic_window_docs[k].append(doc_id)

    # -- competitor daily counts + window doc ids ----------------------------
    comp_counts: dict[str, dict[Any, int]] = defaultdict(dict)
    rows = await session.execute(
        text(
            "SELECT d.competitor_id::text AS k, (d.published_at AT TIME ZONE 'UTC')::date AS day, "
            "count(*) AS n FROM documents d "
            "WHERE d.status = 'processed' AND d.competitor_id IS NOT NULL "
            "AND d.published_at >= :span_start AND d.published_at < :end "
            "GROUP BY d.competitor_id, day"
        ),
        params,
    )
    for k, day, n in rows:
        comp_counts[k][day] = n

    comp_window_docs: dict[str, list[uuid.UUID]] = defaultdict(list)
    rows = await session.execute(
        text(
            "SELECT d.competitor_id::text AS k, d.id AS doc_id FROM documents d "
            "WHERE d.status = 'processed' AND d.competitor_id IS NOT NULL "
            "AND d.published_at >= :window_start AND d.published_at < :end "
            "ORDER BY d.published_at DESC"
        ),
        params,
    )
    for k, doc_id in rows:
        comp_window_docs[k].append(doc_id)

    signals = _build_series(
        "topic", topic_counts, topic_window_docs, span_start=span_start_date, n_days=n_days
    ) + _build_series(
        "competitor", comp_counts, comp_window_docs, span_start=span_start_date, n_days=n_days
    )

    # Display-name map for the describe prompt (keyed "<type>:<id>").
    names: dict[str, str] = {}
    for topic in (await session.execute(select(Topic.id, Topic.name))).all():
        names[f"topic:{topic.id}"] = topic.name
    for comp in (await session.execute(select(Competitor.id, Competitor.name))).all():
        names[f"competitor:{comp.id}"] = comp.name

    return {"signals": signals, "signal_names": names}


async def _detect_impl(provider: Any, session: AsyncSession, state: TrendState) -> dict[str, Any]:
    """Pure statistics: z-score detection over the aggregated signals (§4.5)."""
    detections = detect_signals(
        state.get("signals", []),
        window_days=state.get("window_days", WINDOW_DAYS),
        baseline_days=state.get("baseline_days", BASELINE_DAYS),
    )
    logger.info("trend_agent.detected", count=len(detections))
    return {"detections": detections}


async def _render_evidence(session: AsyncSession, document_ids: list[uuid.UUID]) -> str:
    """Render ``- "<title>" (<date>): <summary>`` lines for the window documents."""
    if not document_ids:
        return "(no documents)"
    ids = document_ids[:DESCRIBE_MAX_EVIDENCE_DOCS]
    rows = (
        await session.execute(
            select(Document.title, Document.summary, Document.published_at).where(
                Document.id.in_(ids)
            )
        )
    ).all()
    lines: list[str] = []
    for title, summary, published in rows:
        date_str = published.date().isoformat() if published else "?"
        gist = (summary or "").strip().replace("\n", " ")[:160]
        lines.append(f'- "{title}" ({date_str}): {gist}')
    return "\n".join(lines)


async def _describe_trend_impl(
    provider: Any, session: AsyncSession, state: TrendState
) -> dict[str, Any]:
    """gpt-5-mini label per detection; deterministic fallback on a per-detection failure."""
    names = state.get("signal_names", {})
    drafts: list[TrendDraft] = []
    for det in state.get("detections", []):
        display = names.get(f"{det.signal_type}:{det.key}", det.key)
        try:
            evidence = await _render_evidence(session, det.document_ids)
            described = await provider.complete_structured(
                role=ModelRole.SUMMARIZATION,  # gpt-5-mini — descriptive labeling
                system=prompts.DESCRIBE_TREND_SYSTEM,
                prompt=prompts.build_describe_prompt(
                    signal_type=det.signal_type,
                    key=display,
                    z_score=det.z_score,
                    window_count=det.window_count,
                    baseline_mean=det.baseline_mean,
                    document_lines=evidence,
                ),
                schema=TrendDescription,
                ctx=_ctx(state, "describe_trend"),
                max_tokens=DESCRIBE_MAX_TOKENS,
                reasoning_effort=DESCRIBE_REASONING_EFFORT,
            )
            drafts.append(
                TrendDraft(
                    detection=det,
                    name=described.name.strip() or f"Rising activity: {display}",
                    narrative=described.narrative.strip(),
                    direction=described.direction,
                )
            )
        except LLMProviderError as exc:
            # §4.5 failure handling: never block store on one bad detection.
            logger.warning(
                "trend_agent.describe_failed",
                key=det.key,
                signal_type=det.signal_type,
                error=str(exc),
            )
            drafts.append(
                TrendDraft(
                    detection=det,
                    name=f"Rising activity: {display}",
                    narrative=(
                        f"Document velocity for {display} rose to {det.window_count} in the "
                        f"current 7-day window (z-score {det.z_score:.1f})."
                    ),
                    direction="emerging" if det.baseline_mean < 0.5 else "accelerating",
                )
            )
    return {"described": drafts}


async def _store_impl(provider: Any, session: AsyncSession, state: TrendState) -> dict[str, Any]:
    """Upsert ``trends`` (dedupe on signal + key + overlapping active window) + evidence."""
    run_at = _parse_run_at(state["run_at"])
    window_days = state.get("window_days", WINDOW_DAYS)
    window_start = (run_at - timedelta(days=window_days)).date()
    window_end = run_at.date()
    stored: list[str] = []

    for draft in state.get("described", []):
        det = draft["detection"]
        topic_id = uuid.UUID(det.key) if det.signal_type == "topic" else None
        competitor_id = uuid.UUID(det.key) if det.signal_type == "competitor" else None
        status = _DIRECTION_TO_STATUS.get(draft["direction"], "emerging")

        # Dedupe: an existing non-fading trend for the same signal whose window overlaps
        # the new one is refreshed in place rather than duplicated (§4.5 store).
        id_col = Trend.topic_id if topic_id is not None else Trend.competitor_id
        id_val = topic_id if topic_id is not None else competitor_id
        existing = (
            await session.execute(
                select(Trend)
                .where(id_col == id_val)
                .where(Trend.status != "fading")
                .where(Trend.window_end >= window_start)
                .order_by(Trend.last_evaluated_at.desc())
                .limit(1)
            )
        ).scalar_one_or_none()

        if existing is not None:
            existing.title = draft["name"]
            existing.description = draft["narrative"]
            existing.status = status
            existing.z_score = Decimal(str(round(det.z_score, 4)))
            existing.doc_count = det.window_count
            existing.window_start = min(existing.window_start, window_start)
            existing.window_end = window_end
            existing.last_evaluated_at = run_at
            trend = existing
        else:
            trend = Trend(
                topic_id=topic_id,
                competitor_id=competitor_id,
                title=draft["name"],
                description=draft["narrative"],
                status=status,
                z_score=Decimal(str(round(det.z_score, 4))),
                doc_count=det.window_count,
                window_start=window_start,
                window_end=window_end,
                first_detected_at=run_at,
                last_evaluated_at=run_at,
            )
            session.add(trend)
        await session.flush()

        if det.document_ids:
            await session.execute(
                pg_insert(TrendDocument)
                .values([{"trend_id": trend.id, "document_id": d} for d in det.document_ids])
                .on_conflict_do_nothing(constraint="uq_trend_documents_trend_id_document_id")
            )
        stored.append(str(trend.id))

    logger.info("trend_agent.stored", count=len(stored))
    return {"stored_trend_ids": stored}


def _route_after_detect(state: TrendState) -> str:
    """No detections → END (cheap hourly no-op); otherwise describe + store."""
    return "describe_trend" if state.get("detections") else END


def build_trend_graph(provider: Any, session: AsyncSession) -> Any:
    """Build & compile the trend_agent graph (§4.5). Stateless (no checkpointer)."""

    def _wrap(node: str, impl: Any) -> Any:
        wrapped = node_handler(AGENT_NAME, node)(impl)

        async def outer(state: TrendState) -> dict[str, Any]:
            return await wrapped(provider, session, state)  # type: ignore[no-any-return]

        return outer

    graph: Any = StateGraph(TrendState)
    graph.add_node("aggregate_signals", _wrap("aggregate_signals", _aggregate_signals_impl))
    graph.add_node("detect", _wrap("detect", _detect_impl))
    graph.add_node("describe_trend", _wrap("describe_trend", _describe_trend_impl))
    graph.add_node("store", _wrap("store", _store_impl))

    graph.add_edge(START, "aggregate_signals")
    graph.add_edge("aggregate_signals", "detect")
    graph.add_conditional_edges(
        "detect", _route_after_detect, {"describe_trend": "describe_trend", END: END}
    )
    graph.add_edge("describe_trend", "store")
    graph.add_edge("store", END)
    return graph.compile()


async def run_trend_detection(
    provider: Any,
    session: AsyncSession,
    *,
    run_at: datetime | str | None = None,
    trace_id: str | None = None,
    window_days: int = WINDOW_DAYS,
    baseline_days: int = BASELINE_DAYS,
) -> dict[str, Any]:
    """Run one trend-detection pass; return ``{stored_trend_ids, detections}``.

    The caller owns the transaction boundary (the worker/cron commits after). ``run_at``
    is the instant the rolling window ends at (defaults to now); ``window_days`` /
    ``baseline_days`` default to the §4.5 7-day / 56-day values.
    """
    if run_at is None:
        run_at = datetime.now(UTC)
    run_at_str = run_at if isinstance(run_at, str) else run_at.isoformat()
    resolved_trace = trace_id or str(uuid.uuid4())

    graph = build_trend_graph(provider, session)
    initial: TrendState = {
        "run_at": run_at_str,
        "trace_id": resolved_trace,
        "window_days": window_days,
        "baseline_days": baseline_days,
        "errors": [],
    }
    final = await graph.ainvoke(initial)
    return {
        "stored_trend_ids": final.get("stored_trend_ids", []),
        "detections": len(final.get("detections", [])),
    }


__all__ = [
    "AGENT_NAME",
    "TrendState",
    "TrendDraft",
    "build_trend_graph",
    "run_trend_detection",
]
