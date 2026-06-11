"""``alert_agent`` — match events/trends to rules, score severity, create alerts (§4.6).

Graph (§4.6)::

    START -> match_rules ──(0 matches)──> END
                        └──(>0)──> score_severity -> create_alert -> notify -> END

- ``match_rules`` (no LLM): loads the subject (an event or a trend), normalizes it, and
  evaluates every ENABLED ``alert_rules`` row's jsonb ``condition`` against it
  (``event_types`` / ``competitor_ids`` / ``topic_ids`` membership / ``min_confidence`` /
  ``min_z_score``, all AND-ed). Pure predicate evaluation — a rule the user wrote fires
  exactly when its predicate is true. Zero matches ends the run.
- ``score_severity`` (gpt-5-mini): one ``SeverityScore`` for the subject. A provider
  failure degrades to ``low`` ("severity model unavailable"), so the rule floor still
  applies and an alert is always created.
- ``create_alert`` (no LLM): one ``alerts`` row per matched rule, severity =
  max(LLM severity, ``rule.min_severity``) — the floor means the model can only
  escalate, never suppress. Application-layer dedupe per ``(rule, subject)`` so replays
  never double-alert.
- ``notify`` (no LLM): MVP no-op (alerts are created ``open`` = unread; the frontend
  polls ``GET /api/v1/alerts``). The seam for email/webhook channels later.

**Plan reconciliation (§4.6, P4).** §4.6 dedupes via partial unique indexes on
``(alert_rule_id, event_id)`` / ``(alert_rule_id, trend_id)``; those indexes are not in
the P1.5 schema, so dedupe is enforced in the application layer here (a query before
insert). Adding the DB indexes for concurrency-safe dedupe is a Phase-6 migration.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from sqlalchemy import select

from app.agents.graph_utils import node_handler
from app.agents.prompts import alert as prompts
from app.agents.types import NodeError
from app.core.logging import get_logger
from app.llm.models import ModelRole
from app.llm.provider import LLMCallContext, LLMProviderError
from app.models.alert import Alert
from app.models.alert_rule import AlertRule
from app.models.competitor import Competitor
from app.models.event import Event
from app.models.topic import DocumentTopic
from app.models.trend import Trend
from app.schemas.alert import SeverityScore

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

logger = get_logger(__name__)

AGENT_NAME = "alert_agent"

_SEVERITY_ORDER = {"low": 0, "medium": 1, "high": 2, "critical": 3}
SCORE_MAX_TOKENS = 600
SCORE_REASONING_EFFORT = "low"


def _max_severity(a: str, b: str) -> str:
    """Return the higher of two severities on the low < medium < high < critical scale."""
    return a if _SEVERITY_ORDER.get(a, 0) >= _SEVERITY_ORDER.get(b, 0) else b


class _Subject(TypedDict):
    subject_type: str  # "event" | "trend"
    competitor_id: str | None
    topic_ids: list[str]
    event_type: str | None
    confidence: float | None
    z_score: float | None
    title: str
    description: str


class _RuleMatch(TypedDict):
    rule_id: str
    min_severity: str


class AlertState(TypedDict, total=False):
    subject_type: str
    subject_id: str
    trace_id: str
    subject: _Subject
    matched_rules: list[_RuleMatch]
    severity: str | None
    severity_rationale: str | None
    alert_ids: list[str]
    errors: list[NodeError]


def _ctx(state: AlertState, node: str) -> LLMCallContext:
    return LLMCallContext(trace_id=str(state["trace_id"]), agent=AGENT_NAME, node=node)


def _matches(condition: dict[str, Any], subject: _Subject) -> bool:
    """True iff every present predicate in ``condition`` holds for ``subject`` (§4.6)."""
    ets = condition.get("event_types")
    if ets is not None and (subject["event_type"] is None or subject["event_type"] not in ets):
        return False
    comps = condition.get("competitor_ids")
    if comps is not None and (
        subject["competitor_id"] is None or subject["competitor_id"] not in comps
    ):
        return False
    topics = condition.get("topic_ids")
    if topics is not None and not (set(subject["topic_ids"]) & set(topics)):
        return False
    min_conf = condition.get("min_confidence")
    if min_conf is not None and (subject["confidence"] is None or subject["confidence"] < min_conf):
        return False
    min_z = condition.get("min_z_score")
    if min_z is not None and (subject["z_score"] is None or subject["z_score"] < min_z):
        return False
    return True


async def _load_subject(
    session: AsyncSession, subject_type: str, subject_id: uuid.UUID
) -> _Subject:
    """Load + normalize the alerting subject (an event or a trend)."""
    comp_name: str | None = None
    if subject_type == "event":
        event = (await session.execute(select(Event).where(Event.id == subject_id))).scalar_one()
        topic_ids = [
            str(r[0])
            for r in (
                await session.execute(
                    select(DocumentTopic.topic_id).where(
                        DocumentTopic.document_id == event.document_id
                    )
                )
            ).all()
        ]
        if event.competitor_id is not None:
            comp = (
                await session.execute(
                    select(Competitor.name).where(Competitor.id == event.competitor_id)
                )
            ).scalar_one_or_none()
            comp_name = comp
        return _Subject(
            subject_type="event",
            competitor_id=str(event.competitor_id) if event.competitor_id else None,
            topic_ids=topic_ids,
            event_type=event.event_type,
            confidence=float(event.confidence),
            z_score=None,
            title=event.title,
            description=(
                f"{event.event_type} event"
                + (f" for {comp_name}" if comp_name else "")
                + f": {event.title}. {event.summary}"
            ),
        )

    trend = (await session.execute(select(Trend).where(Trend.id == subject_id))).scalar_one()
    if trend.competitor_id is not None:
        comp_name = (
            await session.execute(
                select(Competitor.name).where(Competitor.id == trend.competitor_id)
            )
        ).scalar_one_or_none()
    return _Subject(
        subject_type="trend",
        competitor_id=str(trend.competitor_id) if trend.competitor_id else None,
        topic_ids=[str(trend.topic_id)] if trend.topic_id else [],
        event_type=None,
        confidence=None,
        z_score=float(trend.z_score),
        title=trend.title,
        description=(
            "Velocity trend"
            + (f" for {comp_name}" if comp_name else "")
            + f": {trend.title}. {trend.description} (z-score {float(trend.z_score):.1f})"
        ),
    )


async def _match_rules_impl(
    provider: Any, session: AsyncSession, state: AlertState
) -> dict[str, Any]:
    """Load the subject + evaluate every enabled rule's predicate against it (§4.6)."""
    subject = await _load_subject(session, state["subject_type"], uuid.UUID(state["subject_id"]))
    rules = (
        (await session.execute(select(AlertRule).where(AlertRule.is_enabled.is_(True))))
        .scalars()
        .all()
    )
    matched = [
        _RuleMatch(rule_id=str(r.id), min_severity=r.min_severity)
        for r in rules
        if _matches(r.condition, subject)
    ]
    logger.info("alert_agent.matched", count=len(matched), subject_type=subject["subject_type"])
    return {"subject": subject, "matched_rules": matched}


async def _score_severity_impl(
    provider: Any, session: AsyncSession, state: AlertState
) -> dict[str, Any]:
    """gpt-5-mini severity for the subject; degrade to 'low' on a provider failure (§4.6)."""
    subject = state["subject"]
    try:
        score = await provider.complete_structured(
            role=ModelRole.RERANK,  # gpt-5-mini
            system=prompts.SCORE_SEVERITY_SYSTEM,
            prompt=prompts.build_score_prompt(
                subject_type=subject["subject_type"], description=subject["description"]
            ),
            schema=SeverityScore,
            ctx=_ctx(state, "score_severity"),
            max_tokens=SCORE_MAX_TOKENS,
            reasoning_effort=SCORE_REASONING_EFFORT,
        )
        return {"severity": score.severity, "severity_rationale": score.rationale}
    except LLMProviderError as exc:
        logger.warning("alert_agent.score_failed", error=str(exc))
        return {"severity": "low", "severity_rationale": "severity model unavailable"}


async def _create_alert_impl(
    provider: Any, session: AsyncSession, state: AlertState
) -> dict[str, Any]:
    """One alert per matched rule (severity = max(LLM, rule floor)); dedupe per subject."""
    subject = state["subject"]
    subject_id = uuid.UUID(state["subject_id"])
    is_event = subject["subject_type"] == "event"
    llm_sev = state.get("severity") or "low"
    rationale = state.get("severity_rationale") or ""

    created: list[str] = []
    for match in state.get("matched_rules", []):
        rule_id = uuid.UUID(match["rule_id"])
        final_sev = _max_severity(llm_sev, match["min_severity"])

        dedupe = select(Alert.id).where(Alert.alert_rule_id == rule_id)
        dedupe = (
            dedupe.where(Alert.event_id == subject_id)
            if is_event
            else dedupe.where(Alert.trend_id == subject_id)
        )
        if (await session.execute(dedupe)).first() is not None:
            continue

        alert = Alert(
            alert_rule_id=rule_id,
            event_id=subject_id if is_event else None,
            trend_id=None if is_event else subject_id,
            title=f"Alert: {subject['title']}"[:300],
            body=rationale or subject["description"][:300],
            severity=final_sev,
        )
        session.add(alert)
        await session.flush()
        created.append(str(alert.id))

    logger.info("alert_agent.created", count=len(created))
    return {"alert_ids": created}


async def _notify_impl(provider: Any, session: AsyncSession, state: AlertState) -> dict[str, Any]:
    """MVP no-op: alerts are created ``open`` (unread); frontend polls GET /alerts (§4.6)."""
    return {}


def _route_after_match(state: AlertState) -> str:
    return "score_severity" if state.get("matched_rules") else END


def build_alert_graph(provider: Any, session: AsyncSession) -> Any:
    """Build & compile the alert_agent graph (§4.6). Stateless."""

    def _wrap(node: str, impl: Any) -> Any:
        wrapped = node_handler(AGENT_NAME, node)(impl)

        async def outer(state: AlertState) -> dict[str, Any]:
            return await wrapped(provider, session, state)  # type: ignore[no-any-return]

        return outer

    graph: Any = StateGraph(AlertState)
    graph.add_node("match_rules", _wrap("match_rules", _match_rules_impl))
    graph.add_node("score_severity", _wrap("score_severity", _score_severity_impl))
    graph.add_node("create_alert", _wrap("create_alert", _create_alert_impl))
    graph.add_node("notify", _wrap("notify", _notify_impl))

    graph.add_edge(START, "match_rules")
    graph.add_conditional_edges(
        "match_rules", _route_after_match, {"score_severity": "score_severity", END: END}
    )
    graph.add_edge("score_severity", "create_alert")
    graph.add_edge("create_alert", "notify")
    graph.add_edge("notify", END)
    return graph.compile()


async def run_alert_evaluation(
    provider: Any,
    session: AsyncSession,
    *,
    subject_type: str,
    subject_id: str | uuid.UUID,
    trace_id: str | None = None,
) -> dict[str, Any]:
    """Evaluate alert rules for one event/trend; return ``{alert_ids, matched}``.

    The caller owns the transaction boundary (the worker commits after).
    """
    graph = build_alert_graph(provider, session)
    initial: AlertState = {
        "subject_type": subject_type,
        "subject_id": str(subject_id),
        "trace_id": trace_id or str(uuid.uuid4()),
        "errors": [],
    }
    final = await graph.ainvoke(initial)
    return {
        "alert_ids": final.get("alert_ids", []),
        "matched": len(final.get("matched_rules", [])),
    }


__all__ = [
    "AGENT_NAME",
    "AlertState",
    "build_alert_graph",
    "run_alert_evaluation",
]
