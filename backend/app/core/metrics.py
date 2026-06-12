"""Prometheus metrics for the backend process (§12 Observability).

Exposed at ``GET /metrics`` (outside ``/api/v1``, scraped by Prometheus). A
private :class:`CollectorRegistry` keeps the exposition to Pathword's own series
(no default process/gc noise). Request count + latency are recorded by the HTTP
middleware; the documents-by-status gauge and the per-agent LLM-cost gauge are
refreshed from the DB on each scrape, so ``llm_calls`` (the cost system of record,
§7.8.4) stays authoritative and the values survive process restarts.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.requests import Request
from starlette.responses import Response

from app.models.document import Document
from app.models.llm_call import LLMCall

REGISTRY = CollectorRegistry()

HTTP_REQUESTS = Counter(
    "pathword_http_requests_total",
    "Total HTTP requests by method, matched route, and status code.",
    ["method", "path", "status"],
    registry=REGISTRY,
)
HTTP_DURATION = Histogram(
    "pathword_http_request_duration_seconds",
    "HTTP request latency in seconds by method and matched route.",
    ["method", "path"],
    registry=REGISTRY,
)
DOCUMENTS_BY_STATUS = Gauge(
    "pathword_documents",
    "Documents by ingestion status (refreshed from the DB on scrape).",
    ["status"],
    registry=REGISTRY,
)
LLM_COST_USD = Gauge(
    "pathword_llm_cost_usd_total",
    "Cumulative LLM cost in USD by agent, sourced from llm_calls.",
    ["agent"],
    registry=REGISTRY,
)


async def http_metrics_middleware(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Record request count + latency, labelled by the matched route template.

    Using the route *template* (e.g. ``/api/v1/documents/{document_id}``) instead
    of the raw path keeps label cardinality bounded; unmatched requests collapse to
    ``unmatched``.
    """
    start = time.perf_counter()
    response = await call_next(request)
    duration = time.perf_counter() - start
    route = request.scope.get("route")
    path = getattr(route, "path", None) or "unmatched"
    HTTP_REQUESTS.labels(method=request.method, path=path, status=str(response.status_code)).inc()
    HTTP_DURATION.labels(method=request.method, path=path).observe(duration)
    return response


async def refresh_db_gauges(session: AsyncSession) -> None:
    """Repopulate the DB-derived gauges (documents by status, LLM cost by agent)."""
    DOCUMENTS_BY_STATUS.clear()
    doc_rows = (
        await session.execute(select(Document.status, func.count()).group_by(Document.status))
    ).all()
    for status, count in doc_rows:
        DOCUMENTS_BY_STATUS.labels(status=status).set(int(count))

    LLM_COST_USD.clear()
    cost_rows = (
        await session.execute(
            select(LLMCall.agent, func.coalesce(func.sum(LLMCall.cost_usd), 0)).group_by(
                LLMCall.agent
            )
        )
    ).all()
    for agent, cost in cost_rows:
        LLM_COST_USD.labels(agent=agent).set(float(cost))


async def render_metrics(session: AsyncSession) -> Response:
    """Refresh DB gauges and return the Prometheus exposition (the ``/metrics`` body)."""
    await refresh_db_gauges(session)
    return Response(content=generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)
