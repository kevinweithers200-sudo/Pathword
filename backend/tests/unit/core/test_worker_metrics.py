"""Unit tests for the worker Prometheus metrics helpers (§12).

The recording helpers are best-effort (no-throw); these assert they update the
private worker registry and swallow errors so an observability fault can never
break a job.
"""

from __future__ import annotations

from app.core import worker_metrics as wm


def test_record_ingestion_updates_counter_and_histogram() -> None:
    wm.record_ingestion("ingested", 2.5)
    value = wm.WORKER_REGISTRY.get_sample_value(
        "pathword_ingestion_documents_total", {"result": "ingested"}
    )
    assert value is not None and value >= 1
    hist_count = wm.WORKER_REGISTRY.get_sample_value(
        "pathword_ingestion_document_duration_seconds_count"
    )
    assert hist_count is not None and hist_count >= 1


def test_record_cron_success_sets_timestamp() -> None:
    wm.record_cron_success("detect_trends")
    value = wm.WORKER_REGISTRY.get_sample_value(
        "pathword_cron_last_success_timestamp", {"job": "detect_trends"}
    )
    assert value is not None and value > 0


async def test_sample_queue_depth_sets_gauge() -> None:
    class _Redis:
        default_queue_name = "arq:queue"

        async def zcard(self, name: str) -> int:
            return 7

    await wm.sample_queue_depth(_Redis())
    assert wm.WORKER_REGISTRY.get_sample_value("pathword_arq_queue_depth") == 7


async def test_sample_queue_depth_swallows_errors() -> None:
    class _BadRedis:
        default_queue_name = "arq:queue"

        async def zcard(self, name: str) -> int:
            raise RuntimeError("redis down")

    # Must not raise — observability failures never break a job.
    await wm.sample_queue_depth(_BadRedis())
