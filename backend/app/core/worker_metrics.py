"""Prometheus metrics for the ARQ worker process (§12 Observability).

The worker is a separate process from the API, so it owns its OWN registry and
exposition server (on ``:9191`` by default, scraped by Prometheus in the
``observability`` profile). A private :class:`CollectorRegistry` keeps the output
to Pathword's own series.

Series:
- ``pathword_worker_up`` — 1 while the worker is alive.
- ``pathword_arq_queue_depth`` — pending jobs in the arq queue (updated on each job start).
- ``pathword_ingestion_documents_total{result}`` — per-document outcomes (ingested|failed).
- ``pathword_ingestion_document_duration_seconds`` — per-document pipeline latency.
- ``pathword_cron_last_success_timestamp{job}`` — unix ts of each cron job's last success.

All recording helpers are no-throw best-effort: an observability failure must never
break a job.
"""

from __future__ import annotations

import time
from typing import Any

import structlog
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, start_http_server

logger = structlog.get_logger(__name__)

WORKER_REGISTRY = CollectorRegistry()

WORKER_UP = Gauge(
    "pathword_worker_up",
    "1 while the ARQ worker process is alive.",
    registry=WORKER_REGISTRY,
)
ARQ_QUEUE_DEPTH = Gauge(
    "pathword_arq_queue_depth",
    "Pending jobs in the arq queue (sampled on each job start).",
    registry=WORKER_REGISTRY,
)
INGESTION_DOCS = Counter(
    "pathword_ingestion_documents_total",
    "Per-document ingestion outcomes by result.",
    ["result"],
    registry=WORKER_REGISTRY,
)
INGESTION_DURATION = Histogram(
    "pathword_ingestion_document_duration_seconds",
    "Per-document ingestion pipeline latency in seconds.",
    registry=WORKER_REGISTRY,
    buckets=(0.5, 1, 2, 5, 10, 20, 30, 60, 120),
)
CRON_LAST_SUCCESS = Gauge(
    "pathword_cron_last_success_timestamp",
    "Unix timestamp of each cron job's last successful completion.",
    ["job"],
    registry=WORKER_REGISTRY,
)

_server_started = False


def start_worker_metrics_server(port: int) -> None:
    """Start the worker's Prometheus exposition server once (idempotent, best-effort)."""
    global _server_started
    if _server_started:
        return
    try:
        start_http_server(port, registry=WORKER_REGISTRY)
        WORKER_UP.set(1)
        _server_started = True
        logger.info("worker.metrics_server_started", port=port)
    except Exception as exc:  # noqa: BLE001 — observability must never crash the worker.
        logger.warning("worker.metrics_server_failed", port=port, error=str(exc))


def record_ingestion(result: str, duration_seconds: float) -> None:
    """Record one document's outcome (``ingested``|``failed``) + its pipeline latency."""
    try:
        INGESTION_DOCS.labels(result=result).inc()
        INGESTION_DURATION.observe(max(0.0, duration_seconds))
    except Exception as exc:  # noqa: BLE001
        logger.warning("worker.metrics_ingestion_failed", error=str(exc))


def record_cron_success(job: str) -> None:
    """Stamp a cron job's last-success timestamp (for staleness alerting)."""
    try:
        CRON_LAST_SUCCESS.labels(job=job).set(time.time())
    except Exception as exc:  # noqa: BLE001
        logger.warning("worker.metrics_cron_failed", job=job, error=str(exc))


async def sample_queue_depth(redis: Any) -> None:
    """Update the queue-depth gauge from arq's queue (best-effort)."""
    try:
        depth = await redis.zcard(redis.default_queue_name)
        ARQ_QUEUE_DEPTH.set(int(depth))
    except Exception as exc:  # noqa: BLE001
        logger.warning("worker.metrics_queue_depth_failed", error=str(exc))
