"""Integration test for the Prometheus ``/metrics`` endpoint (§12 Observability).

Asserts the exposition renders, the HTTP middleware records a request series, and
the DB-derived documents gauge reflects seeded data.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

import httpx
import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document import Document
from app.models.source import Source

pytestmark = pytest.mark.integration


async def test_metrics_endpoint_exposes_series(
    app_client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    source = Source(name=f"src-{uuid.uuid4()}", source_type="mock", source_key="mock")
    db_session.add(source)
    await db_session.flush()
    db_session.add(
        Document(
            source_id=source.id,
            doc_type="press_release",
            title="Metrics fixture",
            published_at=datetime(2026, 6, 9, tzinfo=UTC),
            raw_text="body",
            content_hash=f"{uuid.uuid4().hex}{uuid.uuid4().hex}"[:64],
            language="en",
            status="processed",
            is_synthetic=True,
        )
    )
    await db_session.flush()

    # A prior request so the HTTP middleware has a series to expose (recorded after
    # the response, so it lands in this subsequent scrape).
    await app_client.get("/api/v1/users/me")

    resp = await app_client.get("/metrics")
    assert resp.status_code == 200
    body = resp.text

    # Metric families are present.
    assert "pathword_http_requests_total" in body
    assert "pathword_http_request_duration_seconds" in body
    assert "pathword_documents" in body
    assert "pathword_llm_cost_usd_total" in body

    # The middleware recorded the prior request under its route template.
    assert 'path="/api/v1/users/me"' in body
    # The DB gauge reflects the seeded processed document.
    assert 'pathword_documents{status="processed"}' in body
