"""Unit tests for MockSourceConnector and the CONNECTOR_REGISTRY (P2.3).

These tests are PURE unit tests — they read ``data/mock/`` files directly and
need no database fixtures.  All tests are async (asyncio_mode=auto in
pyproject.toml), collected with ``async def test_...`` naming.
"""

from __future__ import annotations

import inspect
import json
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

# Resolve the real data/mock directory from this test file's location.
# tests/unit/ingestion/ → tests/unit/ → tests/ → backend/ → repo root → data/mock
_MOCK_DATA_DIR = Path(__file__).resolve().parents[4] / "data" / "mock"
_EXCLUDED = frozenset({"manifest.json", "GROUND_TRUTH.json"})


def _count_docs_after(since: datetime) -> int:
    """Compute the exact number of mock docs with published_at strictly > since.

    Reads the on-disk JSON files directly so the expected count is always
    in sync with the corpus (robust to future data changes).
    """
    count = 0
    for path in _MOCK_DATA_DIR.glob("*.json"):
        if path.name in _EXCLUDED:
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        pub = datetime.fromisoformat(raw["published_at"].replace("Z", "+00:00"))
        if pub > since:
            count += 1
    return count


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


async def test_fetch_all_returns_full_corpus() -> None:
    """fetch(None) yields the full corpus (150 generated + 8 crypto-surge supplement, #36)."""
    conn = MockSourceConnector()
    docs: list[RawDocument] = [doc async for doc in conn.fetch(None)]
    assert len(docs) == 158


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
    """fetch(since=midpoint) yields exactly the expected number of newer records.

    The expected count is computed by reading the on-disk corpus directly, so
    this test stays accurate if the data files ever change.
    """
    expected = _count_docs_after(_MIDPOINT)
    conn = MockSourceConnector()
    docs = [doc async for doc in conn.fetch(_MIDPOINT)]
    assert len(docs) == expected, (
        f"Expected {expected} docs after midpoint={_MIDPOINT}, got {len(docs)}"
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


# ---------------------------------------------------------------------------
# M2 — healthcheck False for valid JSON but missing generated_with.count
# ---------------------------------------------------------------------------


async def test_healthcheck_malformed_manifest_returns_false(tmp_path: Path) -> None:
    """healthcheck() returns False when manifest is valid JSON but missing
    the 'generated_with.count' key (e.g. wrong structure).
    """
    # manifest.json is valid JSON but lacks the 'generated_with' key entirely
    manifest = {"files": [], "note": "missing generated_with key"}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    conn = MockSourceConnector(mock_dir=tmp_path)
    result = await conn.healthcheck()
    assert result is False


# ---------------------------------------------------------------------------
# M3 — fetch returns a real async generator (not a coroutine or list)
# ---------------------------------------------------------------------------


async def test_fetch_returns_async_generator() -> None:
    """conn.fetch(None) must be a real async generator object.

    This proves the method uses ``yield`` (not return-a-list or batch-return),
    and would catch a future refactor that accidentally breaks the streaming
    contract.
    """
    conn = MockSourceConnector()
    gen = conn.fetch(None)
    assert inspect.isasyncgen(gen), f"fetch() must return an async generator, got {type(gen)!r}"
    # Drain it to avoid ResourceWarning about unawaited coroutines
    async for _ in gen:
        pass


# ---------------------------------------------------------------------------
# I1 — malformed JSON file is skipped without aborting the stream
# ---------------------------------------------------------------------------


async def test_fetch_skips_malformed_json_continues(tmp_path: Path) -> None:
    """A corrupt JSON file must be skipped (logged) without killing the stream.

    Setup: tmp dir with manifest + 2 valid docs + 1 malformed JSON file.
    Expected: fetch yields exactly 2 RawDocuments, raises no exception.
    """
    # Build minimal valid doc JSON matching MockDocument schema
    valid_doc_template = {
        "doc_type": "news_article",
        "source_name": "Test Source",
        "title": "Test Title",
        "url": "https://example.com/test",
        "published_at": "2026-01-15T12:00:00Z",
        "competitor_name": None,
        "body_markdown": "# Test Heading\n\nSome body text.",
        "is_synthetic": True,
    }

    doc1 = {**valid_doc_template, "id": "doc-mock-0001"}
    doc2 = {**valid_doc_template, "id": "doc-mock-0002", "title": "Test Title Two"}

    (tmp_path / "doc-mock-0001.json").write_text(json.dumps(doc1), encoding="utf-8")
    (tmp_path / "doc-mock-0002.json").write_text(json.dumps(doc2), encoding="utf-8")
    # Malformed JSON — not valid JSON at all
    (tmp_path / "doc-mock-0099.json").write_text("{ broken json !!!", encoding="utf-8")

    # manifest.json with count=2 (only the two valid docs)
    manifest = {"generated_with": {"count": 2}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    conn = MockSourceConnector(mock_dir=tmp_path)
    docs = [doc async for doc in conn.fetch(None)]

    assert len(docs) == 2, f"Expected 2 valid docs (malformed skipped), got {len(docs)}"
    assert not any(isinstance(exc, Exception) for exc in docs), (
        "fetch must yield RawDocuments only, not exceptions"
    )
