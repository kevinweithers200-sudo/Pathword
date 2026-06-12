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


class TopicResponse(ApiModel):
    """One ``topics`` row for ``GET /api/v1/topics`` (feed/filter options, §7.6)."""

    id: uuid.UUID
    name: str
    slug: str
    description: str
    document_count: int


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
    # Per-day in-window document counts for the card sparkline (oldest→newest).
    velocity_series: list[int]
    created_at: datetime


class TrendEvidenceItem(ApiModel):
    """A document linked to a trend via ``trend_documents`` (the evidence drawer, §4.5)."""

    document_id: uuid.UUID
    title: str
    doc_type: str
    published_at: datetime
    competitor_id: uuid.UUID | None
    competitor_name: str | None
    weight: float


class TrendDetail(ApiModel):
    """``GET /api/v1/trends/{id}`` — a trend + its evidence documents (§4.5)."""

    id: uuid.UUID
    title: str
    description: str
    status: str
    z_score: float
    doc_count: int
    window_start: date
    window_end: date
    topic_id: uuid.UUID | None
    topic_name: str | None
    competitor_id: uuid.UUID | None
    competitor_name: str | None
    first_detected_at: datetime
    last_evaluated_at: datetime
    velocity_series: list[int]
    evidence: list[TrendEvidenceItem]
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


class AuditLogItem(ApiModel):
    """One ``audit_log`` row for ``GET /api/v1/admin/audit-log`` (§7.8.5, §13.4).

    ``detail`` is the ``audit_log.detail`` jsonb passed through verbatim (snake_case
    keys per §7.6.4). ``userId`` is nullable (a failed login by an unknown email, or
    a system action, has no user).
    """

    id: uuid.UUID
    user_id: uuid.UUID | None
    action: str
    resource_type: str
    resource_id: uuid.UUID | None
    detail: dict[str, Any]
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


class DocumentListItem(ApiModel):
    """One ``documents`` row for the ``GET /api/v1/documents`` feed (§7.6).

    ``sourceName`` / ``competitorName`` are joined in by the router (the document's
    competitor is nullable, so ``competitorName`` may be ``null``). The feed is the
    metadata view — the full markdown body lives on ``GET /documents/{id}``.
    """

    id: uuid.UUID
    title: str
    doc_type: str
    published_at: datetime
    source_name: str
    competitor_id: uuid.UUID | None
    competitor_name: str | None
    summary: str | None
    url: str | None
    is_synthetic: bool
    created_at: datetime


class DocumentEntityItem(ApiModel):
    """An extracted entity on the document-detail entities tab (§7.6, §5.3)."""

    id: uuid.UUID
    entity_type: str
    name: str
    normalized_name: str
    competitor_id: uuid.UUID | None
    confidence: float
    mention_count: int


class DocumentTopicItem(ApiModel):
    """A classified topic on the document-detail topics tab (§7.6, §5.3)."""

    topic_id: uuid.UUID
    name: str
    slug: str
    confidence: float


class DocumentDetail(ApiModel):
    """``GET /api/v1/documents/{id}`` — full document + entities/topics/events (§7.6).

    ``bodyMarkdown`` is the document's ``raw_text`` (the mock corpus stores the
    body as markdown). ``entities`` / ``topics`` / ``events`` back the detail-page
    sidebar tabs; ``events`` reuses :class:`EventResponse` (joined competitorName).
    """

    id: uuid.UUID
    title: str
    doc_type: str
    published_at: datetime
    source_name: str
    url: str | None
    competitor_id: uuid.UUID | None
    competitor_name: str | None
    summary: str | None
    body_markdown: str
    language: str
    is_synthetic: bool
    metadata: dict[str, Any]
    entities: list[DocumentEntityItem]
    topics: list[DocumentTopicItem]
    events: list[EventResponse]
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
    "TopicResponse",
    "TrendResponse",
    "TrendEvidenceItem",
    "TrendDetail",
    "InsightResponse",
    "AlertResponse",
    "BriefingResponse",
    "EventResponse",
    "DocumentListItem",
    "DocumentEntityItem",
    "DocumentTopicItem",
    "DocumentDetail",
    "CompetitorResponse",
    "RecentEventItem",
    "TopTopicStat",
    "WeekActivityStat",
    "CompetitorStats",
    "CompetitorProfile",
]
