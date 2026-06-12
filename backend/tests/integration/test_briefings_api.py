"""Integration tests for ``POST /api/v1/briefings`` regeneration (§7.7.4, FR-23).

Drives the real FastAPI app over ASGI with the per-test savepoint-isolated
``db_session`` and a STUBBED ARQ pool (captures ``enqueue_job`` + emulates the
Redis SET-NX/GET/DELETE the in-flight guard uses) — no Redis, no worker, no LLM
spend. A 202 proves the enqueue + audit contract; a second call proves the
per-day in-flight 409 guard.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime

import httpx
import pytest
import pytest_asyncio
from httpx import ASGITransport
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_arq_pool
from app.core.db import get_db_session
from app.core.security import create_access_token, hash_password
from app.main import create_app
from app.models.audit_log import AuditLog
from app.models.user import User

pytestmark = pytest.mark.integration


class _FakeJob:
    def __init__(self, job_id: str) -> None:
        self.job_id = job_id


class _StubArqPool:
    """Captures enqueue_job + emulates the SET-NX/GET/DELETE in-flight guard (no Redis)."""

    def __init__(self) -> None:
        self.enqueued: list[tuple[str, tuple[object, ...], dict[str, object]]] = []
        self._kv: dict[str, object] = {}
        self._counter = 0

    async def set(
        self, name: str, value: object, nx: bool = False, ex: int | None = None
    ) -> bool | None:
        if nx and name in self._kv:
            return None
        self._kv[name] = value
        return True

    async def get(self, name: str) -> object:
        return self._kv.get(name)

    async def delete(self, *names: str) -> int:
        removed = 0
        for name in names:
            removed += int(self._kv.pop(name, None) is not None)
        return removed

    async def enqueue_job(self, function: str, *args: object, **kwargs: object) -> _FakeJob:
        self._counter += 1
        self.enqueued.append((function, args, kwargs))
        return _FakeJob(f"job{self._counter}")

    def briefing_calls(self) -> list[tuple[object, ...]]:
        return [args for fn, args, _ in self.enqueued if fn == "compose_daily_briefing"]


@pytest.fixture(name="arq_stub")
def _arq_stub() -> _StubArqPool:
    return _StubArqPool()


@pytest_asyncio.fixture(name="client", loop_scope="session")
async def _client(
    db_session: AsyncSession, arq_stub: _StubArqPool
) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app()

    async def _override_db() -> AsyncIterator[AsyncSession]:
        yield db_session

    async def _override_arq() -> _StubArqPool:
        return arq_stub

    app.dependency_overrides[get_db_session] = _override_db
    app.dependency_overrides[get_arq_pool] = _override_arq
    try:
        async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            yield c
    finally:
        app.dependency_overrides.clear()


@pytest_asyncio.fixture(name="users", loop_scope="session")
async def _users(db_session: AsyncSession) -> AsyncIterator[dict[str, object]]:
    """Seed one user per role and mint their bearer tokens."""
    roles = {"admin": "admin", "analyst": "analyst", "pm": "product_manager", "exec": "executive"}
    out: dict[str, object] = {}
    for key, role in roles.items():
        u = User(
            email=f"{key}-{uuid.uuid4()}@pathword.local",
            password_hash=hash_password("Pathword!Demo1"),
            full_name=key.title(),
            role=role,
            is_active=True,
        )
        db_session.add(u)
        out[key] = u
    await db_session.flush()
    for key in roles:
        out[f"{key}_token"] = create_access_token(out[key])  # type: ignore[arg-type]
    yield out


def _auth(token: object) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def test_analyst_regenerates_returns_202_enqueues_and_audits(
    client: httpx.AsyncClient,
    users: dict[str, object],
    arq_stub: _StubArqPool,
    db_session: AsyncSession,
) -> None:
    """analyst POST → 202 {jobId, queued, today}; one compose_daily_briefing enqueued;
    a briefing.generate audit row is written (§7.7.4, §13.4)."""
    resp = await client.post("/api/v1/briefings", headers=_auth(users["analyst_token"]))
    assert resp.status_code == 202, resp.text
    body = resp.json()
    assert body["jobId"].startswith("arq:")
    assert body["status"] == "queued"
    assert body["briefingDate"] == datetime.now(UTC).date().isoformat()

    assert len(arq_stub.briefing_calls()) == 1

    audit = await db_session.scalar(select(AuditLog).where(AuditLog.action == "briefing.generate"))
    assert audit is not None
    assert audit.resource_type == "briefing"
    assert audit.user_id == users["analyst"].id  # type: ignore[attr-defined]
    assert audit.detail["trigger_source"] == "manual"
    assert audit.detail["job_id"] == body["jobId"]
    assert len(audit.detail["persona_set"]) == 3


async def test_admin_can_regenerate(client: httpx.AsyncClient, users: dict[str, object]) -> None:
    """admin is also permitted to regenerate (§13.2.1)."""
    resp = await client.post("/api/v1/briefings", headers=_auth(users["admin_token"]))
    assert resp.status_code == 202, resp.text


async def test_pm_and_exec_forbidden(
    client: httpx.AsyncClient, users: dict[str, object], arq_stub: _StubArqPool
) -> None:
    """product_manager and executive are read-only on briefings → 403 (nothing enqueued)."""
    for token_key in ("pm_token", "exec_token"):
        resp = await client.post("/api/v1/briefings", headers=_auth(users[token_key]))
        assert resp.status_code == 403, resp.text
        assert resp.json()["error"]["code"] == "FORBIDDEN"
    assert len(arq_stub.briefing_calls()) == 0


async def test_unauthenticated_forbidden(client: httpx.AsyncClient) -> None:
    """No token → 401 (envelope)."""
    resp = await client.post("/api/v1/briefings")
    assert resp.status_code == 401, resp.text
    assert resp.json()["error"]["code"] == "AUTH_TOKEN_INVALID"


async def test_second_regeneration_while_in_flight_conflicts(
    client: httpx.AsyncClient, users: dict[str, object], arq_stub: _StubArqPool
) -> None:
    """A second regeneration while one is in flight → 409 with details.activeJobId
    equal to the first job's id (the per-day Redis key serializes them, §7.7.4)."""
    first = await client.post("/api/v1/briefings", headers=_auth(users["analyst_token"]))
    assert first.status_code == 202, first.text
    first_job_id = first.json()["jobId"]

    second = await client.post("/api/v1/briefings", headers=_auth(users["analyst_token"]))
    assert second.status_code == 409, second.text
    err = second.json()["error"]
    assert err["code"] == "DUPLICATE_RESOURCE"
    assert err["details"]["activeJobId"] == first_job_id

    # Only the first call enqueued a job.
    assert len(arq_stub.briefing_calls()) == 1
