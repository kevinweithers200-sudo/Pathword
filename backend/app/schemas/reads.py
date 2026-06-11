"""Response schemas for the Phase-4 intelligence read endpoints (§7.6).

Org-wide intelligence artifacts (trends, insights, alerts, briefings) — camelCase on
the wire via :class:`~app.schemas.common.ApiModel`. Built explicitly from ORM rows by
the routers (Decimals coerced to float).
"""

from __future__ import annotations

import uuid
from datetime import date, datetime
from typing import Any

from app.schemas.common import ApiModel


class TrendResponse(ApiModel):
    id: uuid.UUID
    title: str
    description: str
    status: str
    z_score: float
    doc_count: int
    window_start: date
    window_end: date
    topic_id: uuid.UUID | None
    competitor_id: uuid.UUID | None
    first_detected_at: datetime
    last_evaluated_at: datetime
    created_at: datetime


class InsightResponse(ApiModel):
    id: uuid.UUID
    insight_type: str
    title: str
    body_markdown: str
    impact_level: str
    confidence: float
    competitor_id: uuid.UUID | None
    event_id: uuid.UUID | None
    trend_id: uuid.UUID | None
    payload: dict[str, Any]
    created_by_agent: str
    created_at: datetime


class AlertResponse(ApiModel):
    id: uuid.UUID
    alert_rule_id: uuid.UUID | None
    event_id: uuid.UUID | None
    trend_id: uuid.UUID | None
    title: str
    body: str
    severity: str
    status: str
    acknowledged_at: datetime | None
    created_at: datetime


class BriefingResponse(ApiModel):
    id: uuid.UUID
    briefing_date: date
    persona: str
    title: str
    body_markdown: str
    stats: dict[str, Any]
    created_at: datetime


class EventResponse(ApiModel):
    """One ``events`` row for ``GET /api/v1/events`` (§7.6.2).

    ``competitor_name`` / ``document_title`` are joined in by the router (the
    event's competitor is nullable, so ``competitorName`` may be ``null``).
    ``payload`` is the jsonb passed through verbatim (snake_case keys).
    """

    id: uuid.UUID
    event_type: str
    title: str
    summary: str
    event_date: date | None
    confidence: float
    competitor_id: uuid.UUID | None
    competitor_name: str | None
    document_id: uuid.UUID
    document_title: str | None
    payload: dict[str, Any]
    created_at: datetime


class CompetitorResponse(ApiModel):
    """One ``competitors`` row for the ``GET /api/v1/competitors`` list (§7.6)."""

    id: uuid.UUID
    name: str
    slug: str
    description: str
    website: str | None
    ticker: str | None
    is_tracked: bool
    created_at: datetime
    updated_at: datetime


class RecentEventItem(ApiModel):
    """A compact event entry on the competitor profile (§7.6.1 ``recentEvents``)."""

    id: uuid.UUID
    event_type: str
    title: str
    event_date: date | None
    confidence: float
    document_id: uuid.UUID


class TopTopicStat(ApiModel):
    """A topic the competitor is most associated with (§7.6.1 ``stats.topTopics``)."""

    topic_id: uuid.UUID
    name: str
    document_count: int


class WeekActivityStat(ApiModel):
    """Per-week document/event activity (§7.6.1 ``stats.activityByWeek``)."""

    week_start: date
    documents: int
    events: int


class CompetitorStats(ApiModel):
    """The §7.6.1 ``stats`` block — SQL aggregates over the trailing window."""

    window_days: int
    document_count: int
    event_counts_by_type: dict[str, int]
    top_topics: list[TopTopicStat]
    activity_by_week: list[WeekActivityStat]


class CompetitorProfile(ApiModel):
    """``GET /api/v1/competitors/{id}`` — profile + recent events + stats (§7.6.1).

    ``segments`` has no dedicated column on ``competitors``; it is derived from the
    competitor's most-associated topic names (the same aggregate that backs
    ``stats.topTopics``) — see the router's ``get_competitor``.
    """

    id: uuid.UUID
    name: str
    description: str
    website: str | None
    segments: list[str]
    recent_events: list[RecentEventItem]
    stats: CompetitorStats
    created_at: datetime
    updated_at: datetime


__all__ = [
    "TrendResponse",
    "InsightResponse",
    "AlertResponse",
    "BriefingResponse",
    "EventResponse",
    "CompetitorResponse",
    "RecentEventItem",
    "TopTopicStat",
    "WeekActivityStat",
    "CompetitorStats",
    "CompetitorProfile",
]
