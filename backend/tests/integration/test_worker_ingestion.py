"""Integration tests for the ARQ ingestion worker functions (P2.7).

Exercises ``app.worker.run_source_ingestion`` and ``app.worker.ingest_document``
**directly** (not through a live ARQ/Redis worker) against the dockerized
``pathword_test`` Postgres, with :class:`~tests.fakes.fake_provider.FakeLLMProvider`
— no OpenAI spend. The worker is given:

- a **fake ARQ ctx** dict whose ``redis`` is a stub that captures every
  ``enqueue_job`` call (so we can assert the fan-out enqueued one
  ``ingest_document`` per new document), and whose ``provider`` is the fake;
- a real **committing** sessionmaker bound to the conftest session-scoped
  ``engine`` — patched in as ``app.worker.get_sessionmaker`` so the worker's
  several short-lived sessions all commit to and see each other in the same real
  ``pathword_test`` DB (the worker spans multiple sessions: the run row, the
  per-doc inserts, the counter bumps, the completion flip — savepoint isolation
  would hide those cross-session writes).

Because these tests commit real rows, each cleans up everything it created (the
source row + its documents CASCADE + its ingestion_runs CASCADE) in a ``finally``,
so the suite is repeatable.

The mock corpus is pointed at a tmp dir holding 3 real mock JSON files (copied
from ``data/mock``) so a run is a small, fast, fully-offline 3-document fan-out.

Coverage:
- **fan-out** — ``run_source_ingestion`` creates a ``running`` ingestion_runs row,
  inserts 3 ``pending`` documents, records ``docs_discovered=3`` +
  ``stats.skipped_duplicates=0``, and enqueues ``ingest_document`` once per doc.
- **per-document drive + completion** — running ``ingest_document`` for each
  enqueued (run_id, document_id) processes every doc, bumps ``docs_ingested``, and
  flips the run to ``completed`` (with ``finished_at`` set) only once all 3 finish.
- **watermark** — a second ``run_source_ingestion`` after a completed run whose
  watermark is past all docs discovers nothing and completes immediately
  (enqueuing zero per-doc jobs).
- **atomic counters** — two concurrent ``ingest_document`` calls on two docs of
  the same run do not lose a count (``docs_ingested`` ends at 2).
- **failed doc counter** — a structural-failure doc increments ``docs_failed``
  (not ``docs_ingested``) and the run still completes (``completed`` is terminal).

All marked ``@pytest.mark.integration`` (needs the test DB).
"""

from __future__ import annotations

import asyncio
import shutil
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

import app.ingestion.connectors.mock as mock_mod
import app.worker as worker_mod
from app.models.document import Document
from app.models.ingestion_run import IngestionRun
from app.models.source import Source
from tests.fakes.fake_provider import FakeLLMProvider

pytestmark = pytest.mark.integration

# data/mock, resolved from this test file: tests/integration/ -> tests/ ->
# backend/ -> repo root -> data/mock.
_REPO_MOCK_DIR = Path(__file__).resolve().parents[3] / "data" / "mock"
_EXCLUDED = frozenset({"manifest.json", "GROUND_TRUTH.json"})


# ---------------------------------------------------------------------------
# Fake ARQ redis stub — captures enqueue_job calls.
# ---------------------------------------------------------------------------


class _FakeArqRedis:
    """Minimal stand-in for the ARQ Redis pool that records ``enqueue_job`` calls.

    The worker only uses ``ctx['redis'].enqueue_job(...)``; this captures each call
    as ``(function_name, args, kwargs)`` so a test can assert what the fan-out
    enqueued without a live Redis.
    """

    def __init__(self) -> None:
        self.enqueued: list[tuple[str, tuple[object, ...], dict[str, object]]] = []

    async def enqueue_job(self, function: str, *args: object, **kwargs: object) -> None:
        self.enqueued.append((function, args, kwargs))

    def ingest_document_calls(self) -> list[tuple[str, str]]:
        """The ``(run_id, document_id)`` pairs enqueued for ``ingest_document``."""
        return [
            (str(args[0]), str(args[1])) for fn, args, _ in self.enqueued if fn == "ingest_document"
        ]


# ---------------------------------------------------------------------------
# Fixtures.
# ---------------------------------------------------------------------------


@pytest.fixture(name="committing_maker")
def _committing_maker(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """An independent, NON-savepoint sessionmaker whose commits hit ``pathword_test``.

    The worker spans multiple short-lived sessions and relies on each one's commit
    being visible to the next; the conftest ``db_session`` savepoint fixture would
    hide those, so (as in the P2.6 durability tests) we build a real committing
    sessionmaker straight off the session-scoped engine.
    """
    return async_sessionmaker(engine, expire_on_commit=False, autoflush=False)


@pytest.fixture(name="patch_worker_sessionmaker")
def _patch_worker_sessionmaker(
    committing_maker: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Point ``app.worker.get_sessionmaker`` at the committing test sessionmaker.

    The worker calls ``get_sessionmaker()`` internally for every session; patching
    it here routes all of the worker's DB work to ``pathword_test`` (the same DB
    the assertions read) instead of the app singleton bound to ``pathword``.
    """
    monkeypatch.setattr(worker_mod, "get_sessionmaker", lambda: committing_maker)


@pytest.fixture(name="mock_corpus_3")
def _mock_corpus_3(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A tmp ``MOCK_DATA_DIR`` holding 3 real mock JSON files (schema-valid).

    Copies the 3 earliest real corpus files into ``tmp_path`` and points the
    connector's default dir at it (via ``mock._default_mock_dir``), so a fan-out
    over this source is a small, deterministic, fully-offline 3-document run.
    Yields the dir.
    """
    sources = sorted(p for p in _REPO_MOCK_DIR.glob("*.json") if p.name not in _EXCLUDED)[:3]
    assert len(sources) == 3, "expected at least 3 mock corpus files"
    for src in sources:
        shutil.copy(src, tmp_path / src.name)
    monkeypatch.setattr(mock_mod, "_default_mock_dir", lambda: tmp_path)
    yield tmp_path


# ---------------------------------------------------------------------------
# Helpers.
# ---------------------------------------------------------------------------


async def _commit_mock_source(maker: async_sessionmaker[AsyncSession]) -> uuid.UUID:
    """Create + COMMIT a ``mock`` Source; return its id."""
    async with maker() as s:
        source = Source(name=f"WorkerSrc {uuid.uuid4()}", source_type="mock", source_key="mock")
        s.add(source)
        await s.flush()
        sid = source.id
        await s.commit()
    return sid


async def _cleanup(maker: async_sessionmaker[AsyncSession], source_id: uuid.UUID) -> None:
    """Delete the source's documents (CASCADE), its runs (CASCADE), then the source."""
    async with maker() as s:
        await s.execute(delete(Document).where(Document.source_id == source_id))
        await s.execute(delete(IngestionRun).where(IngestionRun.source_id == source_id))
        await s.execute(delete(Source).where(Source.id == source_id))
        await s.commit()


def _ctx(redis: _FakeArqRedis, provider: FakeLLMProvider) -> dict[str, object]:
    """A fake ARQ job ctx carrying the redis stub + the fake provider."""
    return {"redis": redis, "provider": provider}


async def _run_row(maker: async_sessionmaker[AsyncSession], run_id: uuid.UUID) -> IngestionRun:
    async with maker() as s:
        run = await s.get(IngestionRun, run_id)
        assert run is not None
        return run


# ---------------------------------------------------------------------------
# Fan-out + per-document drive + completion.
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("patch_worker_sessionmaker", "mock_corpus_3")
async def test_fanout_inserts_pending_and_enqueues_per_doc(
    committing_maker: async_sessionmaker[AsyncSession],
) -> None:
    """run_source_ingestion: running run, 3 pending docs, 3 ingest_document enqueues."""
    source_id = await _commit_mock_source(committing_maker)
    redis = _FakeArqRedis()
    provider = FakeLLMProvider()
    try:
        summary = await worker_mod.run_source_ingestion(_ctx(redis, provider), str(source_id))
        run_id = uuid.UUID(summary["run_id"])

        # The run row exists, is 'running', discovered 3, skipped 0.
        run = await _run_row(committing_maker, run_id)
        assert run.source_id == source_id
        assert run.status == "running"
        assert run.docs_discovered == 3
        assert run.finished_at is None
        assert run.stats.get("skipped_duplicates") == 0

        # Exactly 3 pending documents for the source.
        async with committing_maker() as s:
            docs = (
                (await s.execute(select(Document).where(Document.source_id == source_id)))
                .scalars()
                .all()
            )
        assert len(docs) == 3
        assert all(d.status == "pending" for d in docs)

        # One ingest_document enqueued per doc, all for this run, ids matching.
        enqueued = redis.ingest_document_calls()
        assert len(enqueued) == 3
        assert {rid for rid, _ in enqueued} == {str(run_id)}
        assert {did for _, did in enqueued} == {str(d.id) for d in docs}
    finally:
        await _cleanup(committing_maker, source_id)


@pytest.mark.usefixtures("patch_worker_sessionmaker", "mock_corpus_3")
async def test_full_run_processes_all_docs_and_completes(
    committing_maker: async_sessionmaker[AsyncSession],
) -> None:
    """Fan-out then drive every ingest_document: docs processed, run -> completed."""
    source_id = await _commit_mock_source(committing_maker)
    redis = _FakeArqRedis()
    provider = FakeLLMProvider()
    try:
        summary = await worker_mod.run_source_ingestion(_ctx(redis, provider), str(source_id))
        run_id = uuid.UUID(summary["run_id"])
        enqueued = redis.ingest_document_calls()
        assert len(enqueued) == 3

        # Drive each per-document job (sequentially is fine for the happy path).
        for rid, did in enqueued:
            out = await worker_mod.ingest_document(_ctx(redis, provider), rid, did)
            assert out["status"] == "processed", out

        # Every document reached 'processed' with real chunks.
        async with committing_maker() as s:
            docs = (
                (await s.execute(select(Document).where(Document.source_id == source_id)))
                .scalars()
                .all()
            )
            assert {d.status for d in docs} == {"processed"}

        # The run flipped to completed exactly once, with counters + finished_at.
        run = await _run_row(committing_maker, run_id)
        assert run.status == "completed"
        assert run.docs_ingested == 3
        assert run.docs_failed == 0
        assert run.finished_at is not None
        # Each per-doc run appended its trace id.
        assert len(run.stats.get("trace_ids", [])) == 3
    finally:
        await _cleanup(committing_maker, source_id)


# ---------------------------------------------------------------------------
# Watermark — a second run past all docs discovers nothing.
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("patch_worker_sessionmaker", "mock_corpus_3")
async def test_watermark_second_run_after_completion_discovers_nothing(
    committing_maker: async_sessionmaker[AsyncSession],
) -> None:
    """After a completed run, a re-run's watermark skips everything (zero enqueues).

    The watermark is the prior completed run's ``finished_at``; with all 3 corpus
    docs at/below that timestamp, ``connector.fetch(since=watermark)`` yields
    nothing, so the second run discovers 0 and completes immediately.
    """
    source_id = await _commit_mock_source(committing_maker)
    redis = _FakeArqRedis()
    provider = FakeLLMProvider()
    try:
        # First run: discover + process + complete all 3.
        first = await worker_mod.run_source_ingestion(_ctx(redis, provider), str(source_id))
        for rid, did in redis.ingest_document_calls():
            await worker_mod.ingest_document(_ctx(redis, provider), rid, did)
        first_run = await _run_row(committing_maker, uuid.UUID(first["run_id"]))
        assert first_run.status == "completed"
        assert first_run.finished_at is not None

        # Second run: watermark = first_run.finished_at (UTC, after every doc's
        # published_at, all <= 2026 corpus dates). Discovers nothing.
        redis2 = _FakeArqRedis()
        second = await worker_mod.run_source_ingestion(_ctx(redis2, provider), str(source_id))
        assert second["docs_discovered"] == 0
        assert second["skipped_duplicates"] == 0
        assert redis2.ingest_document_calls() == []

        # The empty second run is completed immediately (no per-doc job to flip it).
        second_run = await _run_row(committing_maker, uuid.UUID(second["run_id"]))
        assert second_run.status == "completed"
        assert second_run.docs_discovered == 0
        assert second_run.finished_at is not None

        # Still exactly 3 documents total (no duplicates inserted).
        async with committing_maker() as s:
            n = await s.execute(
                select(func.count()).select_from(Document).where(Document.source_id == source_id)
            )
            assert int(n.scalar_one()) == 3
    finally:
        await _cleanup(committing_maker, source_id)


# ---------------------------------------------------------------------------
# Atomic counter increment under concurrency.
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("patch_worker_sessionmaker", "mock_corpus_3")
async def test_concurrent_ingest_document_counters_not_lost(
    committing_maker: async_sessionmaker[AsyncSession],
) -> None:
    """Two ingest_document jobs on the same run run concurrently without losing a count.

    The counter bump is a SQL expression (``docs_ingested = docs_ingested + 1``),
    not read-modify-write, so two concurrent jobs each add 1 -> the run ends at 2
    (a lost-update would leave it at 1).
    """
    source_id = await _commit_mock_source(committing_maker)
    redis = _FakeArqRedis()
    provider = FakeLLMProvider()
    try:
        summary = await worker_mod.run_source_ingestion(_ctx(redis, provider), str(source_id))
        run_id = uuid.UUID(summary["run_id"])
        enqueued = redis.ingest_document_calls()
        assert len(enqueued) == 3

        # Run TWO of the three per-doc jobs concurrently (separate sessions each).
        (rid_a, did_a), (rid_b, did_b) = enqueued[0], enqueued[1]
        await asyncio.gather(
            worker_mod.ingest_document(_ctx(redis, provider), rid_a, did_a),
            worker_mod.ingest_document(_ctx(redis, provider), rid_b, did_b),
        )

        run = await _run_row(committing_maker, run_id)
        # Both increments landed: neither lost. The run is still 'running' (the 3rd
        # doc has not been driven, so discovered(3) > ingested(2)+failed(0)).
        assert run.docs_ingested == 2
        assert run.docs_failed == 0
        assert run.status == "running"
        assert run.finished_at is None
    finally:
        await _cleanup(committing_maker, source_id)


# ---------------------------------------------------------------------------
# Failed-document counter — docs_failed (not docs_ingested); run still completes.
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("patch_worker_sessionmaker", "mock_corpus_3")
async def test_failed_document_increments_docs_failed_and_run_completes(
    committing_maker: async_sessionmaker[AsyncSession],
) -> None:
    """A structural-failure doc bumps docs_failed; the run still reaches 'completed'."""
    source_id = await _commit_mock_source(committing_maker)
    redis = _FakeArqRedis()
    ok_provider = FakeLLMProvider()
    # A provider that fails 'embed' -> structural failure -> documents.status='failed'.
    failing_provider = FakeLLMProvider(fail_on={("ingestion_pipeline", "embed")})
    try:
        summary = await worker_mod.run_source_ingestion(_ctx(redis, ok_provider), str(source_id))
        run_id = uuid.UUID(summary["run_id"])
        enqueued = redis.ingest_document_calls()
        assert len(enqueued) == 3

        # First doc fails structurally; the other two succeed.
        first = enqueued[0]
        rest = enqueued[1:]
        failed_out = await worker_mod.ingest_document(
            _ctx(redis, failing_provider), first[0], first[1]
        )
        assert failed_out["status"] == "failed"
        for rid, did in rest:
            ok = await worker_mod.ingest_document(_ctx(redis, ok_provider), rid, did)
            assert ok["status"] == "processed"

        run = await _run_row(committing_maker, run_id)
        assert run.docs_failed == 1
        assert run.docs_ingested == 2
        # 'completed' is terminal even with a failed doc (§7.8.2).
        assert run.status == "completed"
        assert run.finished_at is not None
        # The failed doc is recorded in stats.failed_docs.
        failed_docs = run.stats.get("failed_docs", [])
        assert len(failed_docs) == 1
        assert failed_docs[0]["document_id"] == first[1]
        assert failed_docs[0]["stage"] == "embed"

        # The failed document row is marked failed in the DB.
        async with committing_maker() as s:
            failed_doc = await s.get(Document, uuid.UUID(first[1]))
            assert failed_doc is not None
            assert failed_doc.status == "failed"
    finally:
        await _cleanup(committing_maker, source_id)


# ---------------------------------------------------------------------------
# Fan-out abort — a discovery error marks the run 'failed' (not orphaned 'running').
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("patch_worker_sessionmaker", "mock_corpus_3")
async def test_fanout_discovery_error_marks_run_failed(
    committing_maker: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If discovery raises, the run is stamped 'failed' with the cause + re-raised.

    §7.8.2: ``failed`` means the fan-out job itself aborted, with the cause in
    ``error_detail``. The run row is created before discovery, so even a mid-stream
    failure leaves a terminal ``failed`` run (never an orphaned ``running``), and
    the exception propagates for ARQ to retry.
    """
    source_id = await _commit_mock_source(committing_maker)
    redis = _FakeArqRedis()
    provider = FakeLLMProvider()

    async def _boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("connector exploded mid-discovery")

    monkeypatch.setattr(worker_mod, "_insert_pending_if_new", _boom)
    try:
        with pytest.raises(RuntimeError, match="connector exploded"):
            await worker_mod.run_source_ingestion(_ctx(redis, provider), str(source_id))

        # Exactly one run for the source, terminal 'failed' with the cause recorded.
        async with committing_maker() as s:
            run = (
                await s.execute(select(IngestionRun).where(IngestionRun.source_id == source_id))
            ).scalar_one()
        assert run.status == "failed"
        assert run.finished_at is not None
        assert run.error_detail is not None
        assert "connector exploded" in run.error_detail
        # No per-doc jobs were enqueued (the error fired before the enqueue loop).
        assert redis.ingest_document_calls() == []
    finally:
        await _cleanup(committing_maker, source_id)
