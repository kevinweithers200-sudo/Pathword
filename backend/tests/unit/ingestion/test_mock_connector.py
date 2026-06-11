"""Unit tests for MockSourceConnector and the CONNECTOR_REGISTRY (P2.3).

These tests are PURE unit tests — they read ``data/mock/`` files directly and
need no database fixtures.  All tests are async (asyncio_mode=auto in
pyproject.toml), collected with ``async def test_...`` naming.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from app.ingestion.connectors import CONNECTOR_REGISTRY, MockSourceConnector
from app.ingestion.connectors.base import RawDocument

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# The mock data window declared in manifest.json: 2025-12-10 … 2026-06-10.
# Midpoint ≈ 2026-03-11 (90 days from start).
_WINDOW_START = datetime(2025, 12, 10, tzinfo=UTC)
_WINDOW_END = datetime(2026, 6, 10, tzinfo=UTC)
# Midpoint of the 6-month window (used for since-filtering tests).
_MIDPOINT = _WINDOW_START + (_WINDOW_END - _WINDOW_START) / 2


# ---------------------------------------------------------------------------
# Registry tests (sync — no DB, no async needed)
# ---------------------------------------------------------------------------


def test_registry_contains_mock() -> None:
    """CONNECTOR_REGISTRY must have the 'mock' key mapped to MockSourceConnector."""
    assert "mock" in CONNECTOR_REGISTRY
    assert CONNECTOR_REGISTRY["mock"] is MockSourceConnector


def test_mock_source_key_attribute() -> None:
    """MockSourceConnector.source_key class attribute must equal 'mock'."""
    assert MockSourceConnector.source_key == "mock"


# ---------------------------------------------------------------------------
# fetch(since=None) — full backfill
# ---------------------------------------------------------------------------


async def test_fetch_all_returns_150_records() -> None:
    """fetch(None) yields exactly 150 RawDocuments."""
    conn = MockSourceConnector()
    docs: list[RawDocument] = [doc async for doc in conn.fetch(None)]
    assert len(docs) == 150


async def test_fetch_all_sorted_by_published_at() -> None:
    """Documents are yielded in non-decreasing published_at order."""
    conn = MockSourceConnector()
    docs = [doc async for doc in conn.fetch(None)]
    timestamps = [doc.published_at for doc in docs]
    assert timestamps == sorted(timestamps), (
        "fetch(None) must yield docs in ascending published_at order"
    )


async def test_fetch_all_all_synthetic() -> None:
    """Every document from fetch(None) must have is_synthetic=True."""
    conn = MockSourceConnector()
    docs = [doc async for doc in conn.fetch(None)]
    assert all(doc.is_synthetic for doc in docs), "All mock docs must have is_synthetic=True"


async def test_fetch_all_external_id_pattern() -> None:
    """All external_ids must match the doc-mock-NNNN pattern."""
    import re

    conn = MockSourceConnector()
    pattern = re.compile(r"^doc-mock-\d{4}$")
    docs = [doc async for doc in conn.fetch(None)]
    bad = [doc.external_id for doc in docs if not pattern.match(doc.external_id)]
    assert not bad, f"Bad external_ids: {bad[:5]}"


async def test_fetch_all_returns_raw_documents() -> None:
    """Each yielded item is a RawDocument instance."""
    conn = MockSourceConnector()
    docs = [doc async for doc in conn.fetch(None)]
    assert all(isinstance(doc, RawDocument) for doc in docs)


# ---------------------------------------------------------------------------
# fetch(since=<midpoint>) — incremental / watermark
# ---------------------------------------------------------------------------


async def test_fetch_since_midpoint_count() -> None:
    """fetch(since=midpoint) yields fewer than 150 and more than 0 records."""
    conn = MockSourceConnector()
    docs = [doc async for doc in conn.fetch(_MIDPOINT)]
    assert 0 < len(docs) < 150, (
        f"Expected 0 < count < 150, got {len(docs)} (midpoint={_MIDPOINT})"
    )


async def test_fetch_since_midpoint_all_newer() -> None:
    """Every doc from fetch(since=midpoint) has published_at strictly > midpoint."""
    conn = MockSourceConnector()
    docs = [doc async for doc in conn.fetch(_MIDPOINT)]
    stale = [doc for doc in docs if doc.published_at <= _MIDPOINT]
    assert not stale, (
        f"{len(stale)} docs have published_at <= midpoint={_MIDPOINT}: "
        f"{[d.external_id for d in stale[:3]]}"
    )


async def test_fetch_since_midpoint_sorted() -> None:
    """Incremental fetch is also yielded in ascending published_at order."""
    conn = MockSourceConnector()
    docs = [doc async for doc in conn.fetch(_MIDPOINT)]
    timestamps = [doc.published_at for doc in docs]
    assert timestamps == sorted(timestamps)


async def test_fetch_since_future_yields_nothing() -> None:
    """fetch(since=<future date>) yields zero records."""
    future = datetime(2099, 1, 1, tzinfo=UTC)
    conn = MockSourceConnector()
    docs = [doc async for doc in conn.fetch(future)]
    assert docs == []


# ---------------------------------------------------------------------------
# healthcheck
# ---------------------------------------------------------------------------


async def test_healthcheck_real_data_dir() -> None:
    """healthcheck() returns True against the real data/mock directory."""
    conn = MockSourceConnector()
    result = await conn.healthcheck()
    assert result is True


async def test_healthcheck_empty_dir_returns_false(tmp_path: Path) -> None:
    """healthcheck() returns False against an empty temporary directory."""
    conn = MockSourceConnector(mock_dir=tmp_path)
    result = await conn.healthcheck()
    assert result is False


async def test_healthcheck_missing_dir_returns_false(tmp_path: Path) -> None:
    """healthcheck() returns False when the directory does not exist."""
    conn = MockSourceConnector(mock_dir=tmp_path / "nonexistent")
    result = await conn.healthcheck()
    assert result is False


async def test_healthcheck_wrong_count_returns_false(tmp_path: Path) -> None:
    """healthcheck() returns False when manifest count does not match file count."""
    import json

    manifest = {"generated_with": {"count": 999}, "files": []}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    conn = MockSourceConnector(mock_dir=tmp_path)
    result = await conn.healthcheck()
    assert result is False


# ---------------------------------------------------------------------------
# Custom mock_dir injection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("custom_dir", [Path("/tmp/does_not_exist_xyz")])
async def test_custom_mock_dir_stored(custom_dir: Path) -> None:
    """MockSourceConnector stores the custom mock_dir passed to __init__."""
    conn = MockSourceConnector(mock_dir=custom_dir)
    assert conn._mock_dir == custom_dir
