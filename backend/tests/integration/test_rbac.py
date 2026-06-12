"""Executable RBAC matrix (§13.2.1) — the mirror of ``docs/rbac-matrix.md``.

For every (role, endpoint) cell this asserts the **403 boundary**: a role the
matrix denies receives exactly ``403 FORBIDDEN``; a role it allows receives
anything *other* than 403 (200/201/202/204/404/409/422 — all mean the request
passed the role gate). Using the 403 boundary keeps the matrix robust: path
params use throwaway uuids (the ``require_roles`` dependency runs *before* the
handler, so a denied role 403s even for an unknown id, while an allowed role
reaches a clean 404). The ARQ pool is stubbed so the admin-only enqueue endpoints
reach their role gate instead of failing on a missing pool.

`CASES` IS the matrix — adding a route means adding a row here and in
``docs/rbac-matrix.md``; the two are reviewed together so they cannot drift.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator

import httpx
import pytest
import pytest_asyncio
from httpx import ASGITransport
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_arq_pool
from app.core.db import get_db_session
from app.core.security import create_access_token, hash_password
from app.main import create_app
from app.models.source import Source
from app.models.user import User

pytestmark = pytest.mark.integration

ROLES = ("admin", "analyst", "product_manager", "executive")
ALL = set(ROLES)
ADMIN = {"admin"}
ADMIN_ANALYST = {"admin", "analyst"}


def _u() -> str:
    return str(uuid.uuid4())


# (method, path, json body, allowed roles). Mirrors docs/rbac-matrix.md.
CASES: list[tuple[str, str, dict | None, set[str]]] = [
    # All-role surfaces (no role gate — only that none accidentally 403s).
    ("GET", "/api/v1/users/me", None, ALL),
    ("GET", "/api/v1/documents", None, ALL),
    ("GET", f"/api/v1/documents/{_u()}", None, ALL),
    ("POST", "/api/v1/chat/sessions", {}, ALL),
    ("GET", "/api/v1/chat/sessions", None, ALL),
    ("GET", f"/api/v1/chat/sessions/{_u()}", None, ALL),
    ("DELETE", f"/api/v1/chat/sessions/{_u()}", None, ALL),
    ("GET", "/api/v1/competitors", None, ALL),
    ("GET", f"/api/v1/competitors/{_u()}", None, ALL),
    ("GET", "/api/v1/events", None, ALL),
    ("GET", "/api/v1/trends", None, ALL),
    ("GET", f"/api/v1/trends/{_u()}", None, ALL),
    ("GET", "/api/v1/insights", None, ALL),
    ("POST", "/api/v1/insights", {"eventId": _u()}, ALL),
    ("GET", "/api/v1/alerts", None, ALL),
    ("PATCH", f"/api/v1/alerts/{_u()}", {"status": "acknowledged"}, ALL),
    ("GET", "/api/v1/alert-rules", None, ALL),
    ("POST", "/api/v1/alert-rules", {"name": "rbac-matrix-rule"}, ALL),
    ("PATCH", f"/api/v1/alert-rules/{_u()}", {"name": "x"}, ALL),
    ("DELETE", f"/api/v1/alert-rules/{_u()}", None, ALL),
    ("GET", "/api/v1/briefings", None, ALL),
    ("GET", "/api/v1/briefings/latest", None, ALL),
    ("POST", "/api/v1/auth/logout", None, ALL),
    # Role-differentiated: briefing regeneration is admin + analyst only.
    ("POST", "/api/v1/briefings", None, ADMIN_ANALYST),
    # Admin-only.
    ("POST", "/api/v1/admin/ingestion/runs", {"connector": "mock"}, ADMIN),
    ("GET", "/api/v1/admin/ingestion/runs", None, ADMIN),
    ("GET", f"/api/v1/admin/ingestion/runs/{_u()}", None, ADMIN),
    ("POST", "/api/v1/admin/jobs/run_briefing", None, ADMIN),
    ("GET", "/api/v1/admin/llm-usage", None, ADMIN),
    ("GET", "/api/v1/admin/audit-log", None, ADMIN),
]


class _FakeJob:
    job_id = "rbac-job"


class _StubArqPool:
    """Lets the admin-only enqueue endpoints reach their role gate (no Redis)."""

    def __init__(self) -> None:
        self._kv: dict[str, object] = {}

    async def set(self, name: str, value: object, ex: int | None = None, nx: bool = False) -> bool:
        self._kv[name] = value
        return True

    async def get(self, name: str) -> object:
        return self._kv.get(name)

    async def delete(self, *names: str) -> int:
        for name in names:
            self._kv.pop(name, None)
        return 1

    async def enqueue_job(self, function: str, *args: object, **kwargs: object) -> _FakeJob:
        return _FakeJob()


@pytest_asyncio.fixture(name="rbac", loop_scope="session")
async def _rbac(db_session: AsyncSession) -> AsyncIterator[dict[str, object]]:
    """Seed one user per role (+ tokens) and the mock source; client with stub ARQ."""
    tokens: dict[str, str] = {}
    for role in ROLES:
        user = User(
            email=f"{role}-{uuid.uuid4()}@pathword.local",
            password_hash=hash_password("Pathword!Demo1"),
            full_name=role.title(),
            role=role,
            is_active=True,
        )
        db_session.add(user)
        await db_session.flush()
        tokens[role] = create_access_token(user)
    # The ingestion trigger resolves the seeded mock source; provide it so admin
    # reaches a clean 2xx/409 rather than a provisioning 500 (still never 403).
    db_session.add(Source(name=f"Mock {uuid.uuid4()}", source_type="mock", source_key="mock"))
    await db_session.flush()

    app = create_app()

    async def _override_db() -> AsyncIterator[AsyncSession]:
        yield db_session

    async def _override_arq() -> _StubArqPool:
        return _StubArqPool()

    app.dependency_overrides[get_db_session] = _override_db
    app.dependency_overrides[get_arq_pool] = _override_arq
    try:
        async with httpx.AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            yield {"client": client, "tokens": tokens}
    finally:
        app.dependency_overrides.clear()


@pytest.mark.parametrize("method,path,body,allowed", CASES)
async def test_rbac_matrix_cell(
    rbac: dict[str, object],
    method: str,
    path: str,
    body: dict | None,
    allowed: set[str],
) -> None:
    """Each role hits the endpoint: denied → 403; allowed → anything but 403."""
    client: httpx.AsyncClient = rbac["client"]  # type: ignore[assignment]
    tokens: dict[str, str] = rbac["tokens"]  # type: ignore[assignment]

    for role in ROLES:
        resp = await client.request(
            method, path, json=body, headers={"Authorization": f"Bearer {tokens[role]}"}
        )
        if role in allowed:
            assert resp.status_code != 403, (
                f"{role} should be ALLOWED on {method} {path} but got 403"
            )
        else:
            assert resp.status_code == 403, (
                f"{role} should be DENIED on {method} {path} but got {resp.status_code}"
            )
            assert resp.json()["error"]["code"] == "FORBIDDEN"


async def test_protected_endpoint_requires_auth(rbac: dict[str, object]) -> None:
    """A protected endpoint with no token → 401 (sanity check on the auth gate)."""
    client: httpx.AsyncClient = rbac["client"]  # type: ignore[assignment]
    resp = await client.get("/api/v1/users/me")
    assert resp.status_code == 401, resp.text
    assert resp.json()["error"]["code"] == "AUTH_TOKEN_INVALID"
