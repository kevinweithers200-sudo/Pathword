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


__all__ = ["TrendResponse", "InsightResponse", "AlertResponse", "BriefingResponse"]
