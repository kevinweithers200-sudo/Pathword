"""Alert-rule CRUD request/response schemas (§7.7.2 / §4.6 / FR-24).

The wire shape uses ``eventTypes`` / ``competitorIds`` / ``topicIds`` / ``minSeverity``
/ ``enabled`` (camelCase via :class:`ApiModel`). On the way to the database these
collapse into the ``alert_rules.condition`` jsonb the ``alert_agent`` evaluates
(``event_types`` / ``competitor_ids`` / ``topic_ids`` / ``min_confidence``); the
router omits empty dimensions so "empty array = any" holds (the agent's
``_matches`` treats an absent key as "any" but a present empty list as
"match nothing").
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Literal

from pydantic import Field

from app.schemas.common import ApiModel

Severity = Literal["low", "medium", "high", "critical"]


class AlertRuleCreate(ApiModel):
    """``POST /api/v1/alert-rules`` body (§7.7.2).

    Every dimension is optional; an empty (or omitted) array means "any" for that
    dimension. ``minConfidence`` is the FR-24 minimum event confidence floor.
    """

    name: str = Field(min_length=1, max_length=200)
    description: str = ""
    event_types: list[str] = Field(default_factory=list)
    competitor_ids: list[uuid.UUID] = Field(default_factory=list)
    topic_ids: list[uuid.UUID] = Field(default_factory=list)
    min_confidence: float | None = Field(default=None, ge=0, le=1)
    min_severity: Severity = "low"
    enabled: bool = True


class AlertRuleUpdate(ApiModel):
    """``PATCH /api/v1/alert-rules/{id}`` body — every field optional (partial update).

    Only fields present in the request are changed (``model_fields_set``). A
    provided empty array clears that dimension (→ "any"); a provided
    ``minConfidence`` of ``null`` clears the floor.
    """

    name: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = None
    event_types: list[str] | None = None
    competitor_ids: list[uuid.UUID] | None = None
    topic_ids: list[uuid.UUID] | None = None
    min_confidence: float | None = Field(default=None, ge=0, le=1)
    min_severity: Severity | None = None
    enabled: bool | None = None


class AlertRuleResponse(ApiModel):
    """One ``alert_rules`` row echoed back (§7.7.2 — id/userId/createdAt/updatedAt)."""

    id: uuid.UUID
    user_id: uuid.UUID
    name: str
    description: str
    event_types: list[str]
    competitor_ids: list[uuid.UUID]
    topic_ids: list[uuid.UUID]
    min_confidence: float | None
    min_severity: str
    enabled: bool
    created_at: datetime
    updated_at: datetime


__all__ = ["AlertRuleCreate", "AlertRuleUpdate", "AlertRuleResponse"]
