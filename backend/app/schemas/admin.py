"""Admin ingestion request/response schemas (§7.8.1, §7.8.2).

All inherit :class:`ApiModel`, so they accept snake_case internally and serialize
to camelCase on the wire (``runId``, ``docsDiscovered``, ``costUsd`` …). The
``stats`` jsonb is passed through verbatim with its snake_case keys (the §7.6.4
passthrough rule), so it is typed as an opaque ``dict``, not aliased.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import Field

from app.schemas.common import ApiModel


class IngestionRunTriggerRequest(ApiModel):
    """``POST /admin/ingestion/runs`` body (§7.8.1).

    ``connector`` accepts only ``"mock"`` for the MVP (the field exists so future
    RSS/web/API connectors register under the same endpoint). ``limit`` caps the
    number of new documents fanned out; ``since`` overrides the incremental
    watermark. Both are optional.

    A ``since`` in the FUTURE is accepted on purpose and is an intentional no-op:
    it simply selects no documents newer than that watermark (an empty discovery),
    rather than being rejected as invalid — callers may legitimately pass a forward
    watermark to dry-run the trigger without fanning anything out.
    """

    connector: Literal["mock"] = "mock"
    limit: int | None = Field(default=None, ge=0)
    since: datetime | None = None


class IngestionRunAcceptedResponse(ApiModel):
    """``POST /admin/ingestion/runs`` 202 body (§7.8.1).

    The ``ingestion_runs`` row is created immediately with ``status='running'``
    (no separate queued state), so the response echoes the freshly created run.
    """

    id: uuid.UUID
    connector: str
    status: str
    requested_by: uuid.UUID
    docs_discovered: int
    created_at: datetime


class IngestionRunResponse(ApiModel):
    """One ``ingestion_runs`` row shaped for the list / detail endpoints (§7.8.2).

    Top-level fields map 1:1 onto the ``ingestion_runs`` columns; ``stats`` is the
    jsonb passed through verbatim (snake_case keys). ``costUsd`` is computed live
    as ``sum(cost_usd) FROM llm_calls WHERE trace_id = ANY(stats.trace_ids)`` —
    not a stored column. ``connector`` is the source's ``source_key`` (the MVP has
    only ``"mock"``).
    """

    id: uuid.UUID
    connector: str
    status: str
    started_at: datetime
    finished_at: datetime | None = None
    docs_discovered: int
    docs_ingested: int
    docs_failed: int
    error_detail: str | None = None
    stats: dict[str, Any]
    cost_usd: float
    created_at: datetime
    updated_at: datetime


class JobTriggeredResponse(ApiModel):
    """``POST /admin/jobs/{jobName}`` 202 body (§7.8.3).

    Echoes the enqueued ARQ job id (``arq:<job_id>``), the friendly ``jobName``
    that was requested, and when it was enqueued.
    """

    job_id: str
    job_name: str
    enqueued_at: datetime


class UsageTotals(ApiModel):
    """Aggregate counters for a window or a single group (§7.8.4)."""

    calls: int
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float


class AgentUsage(UsageTotals):
    """One per-agent rollup row."""

    agent: str


class ModelUsage(UsageTotals):
    """One per-model rollup row."""

    model: str


class DayUsage(UsageTotals):
    """One per-day rollup row (``day`` is an ISO ``YYYY-MM-DD`` string)."""

    day: str


class LlmUsageResponse(ApiModel):
    """``GET /admin/llm-usage`` — cost & usage aggregates over ``llm_calls`` (§7.8.4)."""

    from_: datetime = Field(serialization_alias="from", validation_alias="from")
    to: datetime
    totals: UsageTotals
    by_agent: list[AgentUsage]
    by_model: list[ModelUsage]
    by_day: list[DayUsage]
