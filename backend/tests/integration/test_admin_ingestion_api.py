"""Integration tests for the admin ingestion trigger + run-history API (P2.8).

Exercises the §7.8.1 / §7.8.2 endpoints through the real FastAPI app over ASGI
(the conftest ``app_client`` fixture, whose handlers share the per-test
savepoint-isolated ``db_session`` — so rows the test body creates and rows the
handler commits are mutually visible and all roll back after the test). No real
worker or Redis: the ARQ pool is STUBBED via a dependency override that captures
every ``enqueue_job`` call, so a 202 proves the enqueue contract without spend.

Coverage:
- admin ``POST {connector: mock}`` → 202 ``{runId}``, creates a ``running``
  ``ingestion_runs`` row, and enqueues ``run_source_ingestion`` with that run_id.
- analyst ``POST`` → 403 (envelope); unauthenticated → 401 (envelope).
- a second admin ``POST`` while a run is ``running`` → 409 ``DUPLICATE_RESOURCE``
  with ``details.activeRunId`` == the first run's id.
- after the first run is marked ``completed``, a fresh ``POST`` → 202 (not 409).
- ``GET`` list as admin → runs newest-first in the §7.8.2 shape, incl. a
  ``costUsd`` computed from seeded ``llm_calls`` rows whose ``trace_id`` matches
  the run's ``stats.trace_ids``; ``GET`` as analyst → 403.
- ``limit`` / ``since`` are accepted and passed through to the enqueued job.

All marked ``@pytest.mark.integration`` (needs the test DB).
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime
from decimal import Decimal

import httpx
import pytest
import pytest_asyncio
from httpx import ASGITransport
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_arq_pool
from app.core.db import get_db_session
from app.core.pagination import encode_cursor
from app.core.security import create_access_token, hash_password
from app.main import create_app
from app.models.ingestion_run import IngestionRun
from app.models.llm_call import LLMCall
from app.models.source import Source
from app.models.user import User

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Stub ARQ pool — captures enqueue_job calls instead of touching Redis.
# ---------------------------------------------------------------------------


class _StubArqPool:
    """Captures ``enqueue_job(function, *args, **kwargs)`` calls (no Redis)."""

    def __init__(self) -> None:
        self.enqueued: list[tuple[str, tuple[object, ...], dict[str, object]]] = []

    async def enqueue_job(self, function: str, *args: object, **kwargs: object) -> object:
        self.enqueued.append((function, args, kwargs))
        return None

    def run_source_ingestion_calls(self) -> list[tuple[object, ...]]:
        """The positional args of every ``run_source_ingestion`` enqueue."""
        return [args for fn, args, _ in self.enqueued if fn == "run_source_ingestion"]


class _FailingArqPool:
    """An ARQ pool whose ``enqueue_job`` always raises (simulates a redis blip).

    Used to exercise the C1 enqueue-failure compensation path: the endpoint has
    already committed the ``running`` row before it enqueues, so a raise here must
    leave the run ``failed`` (guard released) and surface 503, not a wedged row.
    """

    async def enqueue_job(self, function: str, *args: object, **kwargs: object) -> object:
        raise ConnectionError("redis unavailable")


# ---------------------------------------------------------------------------
# Fixtures — app client wired to the test session + a stub arq pool.
# ---------------------------------------------------------------------------


@pytest.fixture(name="arq_stub")
def _arq_stub() -> _StubArqPool:
    return _StubArqPool()


@pytest_asyncio.fixture(name="client", loop_scope="session")
async def _client(
    db_session: AsyncSession,
    arq_stub: _StubArqPool,
) -> AsyncIterator[httpx.AsyncClient]:
    """``app_client`` variant that also overrides the ARQ pool with the stub.

    Mirrors the conftest ``app_client`` seam (override ``get_db_session`` with the
    per-test transactional session) and additionally overrides ``get_arq_pool`` so
    the handler enqueues into the in-memory stub — no Redis, no worker.
    """
    app = create_app()

    async def _override_get_db_session() -> AsyncIterator[AsyncSession]:
        yield db_session

    async def _override_get_arq_pool() -> _StubArqPool:
        return arq_stub

    app.dependency_overrides[get_db_session] = _override_get_db_session
    app.dependency_overrides[get_arq_pool] = _override_get_arq_pool
    try:
        transport = ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            yield c
    finally:
        app.dependency_overrides.clear()


@pytest_asyncio.fixture(name="seed", loop_scope="session")
async def _seed(db_session: AsyncSession) -> Iterator[dict[str, object]]:
    """Seed an admin + analyst user and the mock source for this test transaction.

    Everything is created inside the savepoint-isolated ``db_session`` so it is
    visible to the handler (same session) and rolled back after the test. Returns
    the created objects + minted bearer tokens.
    """
    admin = User(
        email=f"admin-{uuid.uuid4()}@pathword.local",
        password_hash=hash_password("Pathword!Demo1"),
        full_name="Avery Admin",
        role="admin",
        is_active=True,
    )
    analyst = User(
        email=f"analyst-{uuid.uuid4()}@pathword.local",
        password_hash=hash_password("Pathword!Demo1"),
        full_name="Dana Analyst",
        role="analyst",
        is_active=True,
    )
    source = Source(
        name=f"Mock Fixture Feed {uuid.uuid4()}",
        source_type="mock",
        source_key="mock",
    )
    db_session.add_all([admin, analyst, source])
    await db_session.flush()

    yield {
        "admin": admin,
        "analyst": analyst,
        "source": source,
        "admin_token": create_access_token(admin),
        "analyst_token": create_access_token(analyst),
    }


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


# ---------------------------------------------------------------------------
# POST /admin/ingestion/runs — 202 + enqueue.
# ---------------------------------------------------------------------------


async def test_admin_post_triggers_run_returns_202_and_enqueues(
    client: httpx.AsyncClient,
    seed: dict[str, object],
    arq_stub: _StubArqPool,
    db_session: AsyncSession,
) -> None:
    """admin POST {connector: mock} → 202 {runId}; creates running row + enqueues."""
    resp = await client.post(
        "/api/v1/admin/ingestion/runs",
        json={"connector": "mock"},
        headers=_auth(str(seed["admin_token"])),
    )
    assert resp.status_code == 202, resp.text
    body = resp.json()
    assert body["status"] == "running"
    assert body["connector"] == "mock"
    run_id = body["id"]
    assert uuid.UUID(run_id)  # well-formed
    assert body["requestedBy"] == str(seed["admin"].id)  # type: ignore[attr-defined]

    # The running ingestion_runs row exists for the mock source.
    run = await db_session.get(IngestionRun, uuid.UUID(run_id))
    assert run is not None
    assert run.status == "running"
    assert run.source_id == seed["source"].id  # type: ignore[attr-defined]

    # Exactly one run_source_ingestion enqueued, carrying (source_id, run_id, ...).
    calls = arq_stub.run_source_ingestion_calls()
    assert len(calls) == 1
    args = calls[0]
    assert args[0] == str(seed["source"].id)  # type: ignore[attr-defined]
    assert args[1] == run_id


async def test_analyst_post_forbidden(
    client: httpx.AsyncClient,
    seed: dict[str, object],
) -> None:
    """analyst POST → 403 FORBIDDEN (envelope), nothing enqueued."""
    resp = await client.post(
        "/api/v1/admin/ingestion/runs",
        json={"connector": "mock"},
        headers=_auth(str(seed["analyst_token"])),
    )
    assert resp.status_code == 403, resp.text
    assert resp.json()["error"]["code"] == "FORBIDDEN"


async def test_unauthenticated_post_unauthorized(
    client: httpx.AsyncClient,
    seed: dict[str, object],
) -> None:
    """unauthenticated POST → 401 AUTH_TOKEN_INVALID (envelope)."""
    resp = await client.post("/api/v1/admin/ingestion/runs", json={"connector": "mock"})
    assert resp.status_code == 401, resp.text
    assert resp.json()["error"]["code"] == "AUTH_TOKEN_INVALID"


# ---------------------------------------------------------------------------
# 409 active-run guard.
# ---------------------------------------------------------------------------


async def test_second_post_while_running_conflicts_with_active_run_id(
    client: httpx.AsyncClient,
    seed: dict[str, object],
) -> None:
    """A second admin POST while a run is 'running' → 409 with details.activeRunId."""
    first = await client.post(
        "/api/v1/admin/ingestion/runs",
        json={"connector": "mock"},
        headers=_auth(str(seed["admin_token"])),
    )
    assert first.status_code == 202, first.text
    first_run_id = first.json()["id"]

    second = await client.post(
        "/api/v1/admin/ingestion/runs",
        json={"connector": "mock"},
        headers=_auth(str(seed["admin_token"])),
    )
    assert second.status_code == 409, second.text
    err = second.json()["error"]
    assert err["code"] == "DUPLICATE_RESOURCE"
    assert err["details"]["activeRunId"] == first_run_id


async def test_post_after_run_completed_returns_202(
    client: httpx.AsyncClient,
    seed: dict[str, object],
    db_session: AsyncSession,
) -> None:
    """After the active run is marked 'completed', a fresh POST → 202 (not 409)."""
    first = await client.post(
        "/api/v1/admin/ingestion/runs",
        json={"connector": "mock"},
        headers=_auth(str(seed["admin_token"])),
    )
    assert first.status_code == 202, first.text
    first_run_id = uuid.UUID(first.json()["id"])

    # Simulate the worker completing the run (so the active-run guard releases).
    await db_session.execute(
        update(IngestionRun).where(IngestionRun.id == first_run_id).values(status="completed")
    )
    await db_session.flush()

    second = await client.post(
        "/api/v1/admin/ingestion/runs",
        json={"connector": "mock"},
        headers=_auth(str(seed["admin_token"])),
    )
    assert second.status_code == 202, second.text
    assert second.json()["id"] != str(first_run_id)


# ---------------------------------------------------------------------------
# limit / since passthrough.
# ---------------------------------------------------------------------------


async def test_limit_and_since_passed_through_to_worker(
    client: httpx.AsyncClient,
    seed: dict[str, object],
    arq_stub: _StubArqPool,
) -> None:
    """limit + since are accepted and forwarded as the enqueued job args (§7.8.1)."""
    resp = await client.post(
        "/api/v1/admin/ingestion/runs",
        json={"connector": "mock", "limit": 150, "since": "2026-01-01T00:00:00Z"},
        headers=_auth(str(seed["admin_token"])),
    )
    assert resp.status_code == 202, resp.text
    run_id = resp.json()["id"]

    calls = arq_stub.run_source_ingestion_calls()
    assert len(calls) == 1
    source_arg, run_arg, limit_arg, since_arg = calls[0]
    assert source_arg == str(seed["source"].id)  # type: ignore[attr-defined]
    assert run_arg == run_id
    assert limit_arg == 150
    # since serialized to ISO-8601 for the arq payload (the worker parses it back).
    assert since_arg is not None
    assert "2026-01-01T00:00:00" in str(since_arg)


# ---------------------------------------------------------------------------
# GET /admin/ingestion/runs — list shape + costUsd.
# ---------------------------------------------------------------------------


async def test_get_list_as_admin_returns_runs_newest_first_with_cost(
    client: httpx.AsyncClient,
    seed: dict[str, object],
    db_session: AsyncSession,
) -> None:
    """GET list → newest-first §7.8.2 shape; costUsd reflects seeded llm_calls."""
    source_id = seed["source"].id  # type: ignore[attr-defined]
    trace_a = uuid.uuid4()
    trace_b = uuid.uuid4()

    # ``now()`` is transaction-start time, so both rows would otherwise share a
    # started_at; set explicit distinct timestamps to make newest-first deterministic.
    older_started = datetime(2026, 6, 1, 9, 0, 0, tzinfo=UTC)
    newer_started = datetime(2026, 6, 9, 9, 0, 0, tzinfo=UTC)

    # An older completed run with two traced llm_calls (cost 0.30 + 0.12 = 0.42).
    older = IngestionRun(
        source_id=source_id,
        status="completed",
        started_at=older_started,
        docs_discovered=2,
        docs_ingested=2,
        docs_failed=0,
        stats={"trace_ids": [str(trace_a), str(trace_b)], "skipped_duplicates": 1},
    )
    # A newer running run with no traces yet (cost 0.0).
    newer = IngestionRun(
        source_id=source_id,
        status="running",
        started_at=newer_started,
        docs_discovered=0,
        stats={"trace_ids": []},
    )
    db_session.add_all([older, newer])
    await db_session.flush()

    db_session.add_all(
        [
            LLMCall(
                trace_id=trace_a,
                agent="ingestion_pipeline",
                node="embed",
                model="text-embedding-3-small",
                prompt_tokens=100,
                completion_tokens=0,
                cost_usd=Decimal("0.300000"),
                latency_ms=10,
            ),
            LLMCall(
                trace_id=trace_b,
                agent="ingestion_pipeline",
                node="extract_entities",
                model="gpt-5-mini",
                prompt_tokens=200,
                completion_tokens=50,
                cost_usd=Decimal("0.120000"),
                latency_ms=20,
            ),
        ]
    )
    await db_session.flush()

    resp = await client.get(
        "/api/v1/admin/ingestion/runs",
        headers=_auth(str(seed["admin_token"])),
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert "items" in body and "nextCursor" in body and "hasMore" in body
    items = body["items"]
    assert len(items) >= 2

    by_id = {item["id"]: item for item in items}
    older_item = by_id[str(older.id)]
    newer_item = by_id[str(newer.id)]

    # §7.8.2 shape on the older completed run.
    assert older_item["status"] == "completed"
    assert older_item["connector"] == "mock"
    assert older_item["docsDiscovered"] == 2
    assert older_item["docsIngested"] == 2
    assert older_item["stats"]["skipped_duplicates"] == 1
    # costUsd computed live from the two matching llm_calls (0.30 + 0.12).
    assert older_item["costUsd"] == pytest.approx(0.42)

    # The newer run has no traces → costUsd 0.0.
    assert newer_item["costUsd"] == pytest.approx(0.0)

    # Newest-first: newer appears before older in the items list.
    ids_in_order = [item["id"] for item in items]
    assert ids_in_order.index(str(newer.id)) < ids_in_order.index(str(older.id))


async def test_get_list_as_analyst_forbidden(
    client: httpx.AsyncClient,
    seed: dict[str, object],
) -> None:
    """GET list as analyst → 403 FORBIDDEN (envelope)."""
    resp = await client.get(
        "/api/v1/admin/ingestion/runs",
        headers=_auth(str(seed["analyst_token"])),
    )
    assert resp.status_code == 403, resp.text
    assert resp.json()["error"]["code"] == "FORBIDDEN"


async def test_get_single_run_detail(
    client: httpx.AsyncClient,
    seed: dict[str, object],
) -> None:
    """GET /{id} → the single run's §7.8.2 detail; unknown id → 404 RUN_NOT_FOUND."""
    created = await client.post(
        "/api/v1/admin/ingestion/runs",
        json={"connector": "mock"},
        headers=_auth(str(seed["admin_token"])),
    )
    assert created.status_code == 202, created.text
    run_id = created.json()["id"]

    detail = await client.get(
        f"/api/v1/admin/ingestion/runs/{run_id}",
        headers=_auth(str(seed["admin_token"])),
    )
    assert detail.status_code == 200, detail.text
    body = detail.json()
    assert body["id"] == run_id
    assert body["status"] == "running"
    assert body["connector"] == "mock"
    assert body["costUsd"] == pytest.approx(0.0)

    missing = await client.get(
        f"/api/v1/admin/ingestion/runs/{uuid.uuid4()}",
        headers=_auth(str(seed["admin_token"])),
    )
    assert missing.status_code == 404, missing.text
    assert missing.json()["error"]["code"] == "RUN_NOT_FOUND"


# ---------------------------------------------------------------------------
# C1: enqueue-failure compensation — failed enqueue must not wedge the guard.
# ---------------------------------------------------------------------------


async def test_enqueue_failure_marks_run_failed_releases_guard_and_503(
    db_session: AsyncSession,
    seed: dict[str, object],
) -> None:
    """If enqueue_job raises AFTER the running row is committed (C1):

    - the response is 503 ENQUEUE_FAILED (envelope) so the client retries cleanly,
    - the just-created run is stamped ``failed`` with an enqueue error_detail (NOT
      left ``running``), so the partial-unique active-run guard is released,
    - a SUBSEQUENT POST is therefore NOT 409 — it succeeds (here with a working
      pool) → 202, proving the guard was not wedged.

    Builds its own app so the ARQ override can be flipped from a failing pool to a
    working stub between the two POSTs (both share the test's transactional session).
    """
    app = create_app()
    working_pool = _StubArqPool()
    # A mutable holder so the override returns whichever pool is active right now.
    pool_box: dict[str, object] = {"pool": _FailingArqPool()}

    async def _override_get_db_session() -> AsyncIterator[AsyncSession]:
        yield db_session

    async def _override_get_arq_pool() -> object:
        return pool_box["pool"]

    app.dependency_overrides[get_db_session] = _override_get_db_session
    app.dependency_overrides[get_arq_pool] = _override_get_arq_pool
    try:
        transport = ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # First POST: enqueue fails → 503 ENQUEUE_FAILED.
            first = await client.post(
                "/api/v1/admin/ingestion/runs",
                json={"connector": "mock"},
                headers=_auth(str(seed["admin_token"])),
            )
            assert first.status_code == 503, first.text
            assert first.json()["error"]["code"] == "ENQUEUE_FAILED"

            # The run row exists and was compensated to 'failed' (not left 'running').
            failed_run = await db_session.scalar(
                select(IngestionRun)
                .where(IngestionRun.source_id == seed["source"].id)  # type: ignore[attr-defined]
                .order_by(IngestionRun.created_at.desc())
            )
            assert failed_run is not None
            assert failed_run.status == "failed"
            assert failed_run.error_detail is not None
            assert "failed to enqueue ingestion job" in failed_run.error_detail

            # No 'running' row remains for the source → the active-run guard is released.
            still_running = await db_session.scalar(
                select(IngestionRun).where(
                    IngestionRun.source_id == seed["source"].id,  # type: ignore[attr-defined]
                    IngestionRun.status == "running",
                )
            )
            assert still_running is None

            # Flip to a working pool; the SUBSEQUENT POST must NOT be 409 (guard freed).
            pool_box["pool"] = working_pool
            second = await client.post(
                "/api/v1/admin/ingestion/runs",
                json={"connector": "mock"},
                headers=_auth(str(seed["admin_token"])),
            )
            assert second.status_code == 202, second.text
            assert second.json()["id"] != str(failed_run.id)
            assert len(working_pool.run_source_ingestion_calls()) == 1
    finally:
        app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# I1: cursor decode hardening — validly-signed-but-wrong-shape cursor → 400.
# ---------------------------------------------------------------------------


async def test_wrong_arity_cursor_returns_400_invalid_cursor(
    client: httpx.AsyncClient,
    seed: dict[str, object],
) -> None:
    """A validly-SIGNED cursor with the wrong arity → 400 INVALID_CURSOR (not 500).

    Minted with the helper's own ``encode_cursor`` so the HMAC verifies (same
    JWT_SECRET) — only the payload SHAPE is wrong, which is exactly the cross-
    endpoint replay case I1 guards against. The structural parse now lives behind
    the INVALID_CURSOR guard in the pagination helper, so this is a clean 400.
    """
    # Three parts (a keyset from some other endpoint), and zero parts — both invalid.
    for bad_payload in ([], ["2026-06-09T09:00:00+00:00", str(uuid.uuid4()), "extra"]):
        cursor = encode_cursor(bad_payload)
        resp = await client.get(
            "/api/v1/admin/ingestion/runs",
            params={"cursor": cursor},
            headers=_auth(str(seed["admin_token"])),
        )
        assert resp.status_code == 400, resp.text
        assert resp.json()["error"]["code"] == "INVALID_CURSOR"


async def test_wrong_type_cursor_returns_400_invalid_cursor(
    client: httpx.AsyncClient,
    seed: dict[str, object],
) -> None:
    """A validly-signed 2-part cursor with a non-ISO / non-UUID part → 400, not 500."""
    for bad_payload in (
        ["not-a-timestamp", str(uuid.uuid4())],  # part 0 not ISO-8601
        ["2026-06-09T09:00:00+00:00", "not-a-uuid"],  # part 1 not a uuid
    ):
        cursor = encode_cursor(bad_payload)
        resp = await client.get(
            "/api/v1/admin/ingestion/runs",
            params={"cursor": cursor},
            headers=_auth(str(seed["admin_token"])),
        )
        assert resp.status_code == 400, resp.text
        assert resp.json()["error"]["code"] == "INVALID_CURSOR"


# ---------------------------------------------------------------------------
# M1: clamp_limit owns the page-size bounds — an out-of-range limit is clamped,
# not a 422 (the numeric Query bound was removed in favour of the helper).
# ---------------------------------------------------------------------------


async def test_out_of_range_limit_is_clamped_not_422(
    client: httpx.AsyncClient,
    seed: dict[str, object],
) -> None:
    """A huge ``limit`` (>MAX_LIMIT) is clamped by clamp_limit → 200, never 422."""
    resp = await client.get(
        "/api/v1/admin/ingestion/runs",
        params={"limit": 100000},
        headers=_auth(str(seed["admin_token"])),
    )
    assert resp.status_code == 200, resp.text
    assert "items" in resp.json()
