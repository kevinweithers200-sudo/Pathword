"""Integration tests for the §13.1 session lifecycle: cookie, rotation, logout.

Drives ``/api/v1/auth/*`` over ASGI with the per-test savepoint-isolated
``db_session`` and an in-memory fake Redis (overriding ``get_optional_redis``) so
the JWT denylist runs without a real Redis. The refresh token is exercised as an
httpOnly cookie: each test extracts ``pathword_refresh`` from the login ``Set-Cookie``
and resends it as an explicit ``Cookie`` header (httpx withholds a ``Secure`` cookie
from the jar over the http test transport — the manual header is deterministic).
"""

from __future__ import annotations

import re
import uuid
from collections.abc import AsyncIterator

import httpx
import pytest
import pytest_asyncio
from httpx import ASGITransport
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_optional_redis
from app.core.db import get_db_session
from app.core.security import hash_password
from app.main import create_app
from app.models.audit_log import AuditLog
from app.models.user import User

pytestmark = pytest.mark.integration

_PASSWORD = "CorrectHorse!42"
_COOKIE = "pathword_refresh"


class _FakeRedis:
    """Minimal async Redis fake: get/set(ex,nx)/delete/incr/expire over a dict."""

    def __init__(self) -> None:
        self._kv: dict[str, object] = {}

    async def get(self, name: str) -> object:
        return self._kv.get(name)

    async def set(
        self, name: str, value: object, ex: int | None = None, nx: bool = False
    ) -> bool | None:
        if nx and name in self._kv:
            return None
        self._kv[name] = value
        return True

    async def delete(self, *names: str) -> int:
        removed = 0
        for name in names:
            removed += int(self._kv.pop(name, None) is not None)
        return removed

    async def incr(self, name: str) -> int:
        self._kv[name] = int(self._kv.get(name, 0)) + 1  # type: ignore[arg-type]
        return self._kv[name]  # type: ignore[return-value]

    async def expire(self, name: str, time: int) -> bool:  # noqa: A002
        return name in self._kv


@pytest_asyncio.fixture(name="client", loop_scope="session")
async def _client(db_session: AsyncSession) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app()
    shared_redis = _FakeRedis()

    async def _override_db() -> AsyncIterator[AsyncSession]:
        yield db_session

    async def _override_redis() -> _FakeRedis:
        return shared_redis

    app.dependency_overrides[get_db_session] = _override_db
    app.dependency_overrides[get_optional_redis] = _override_redis
    try:
        async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            yield c
    finally:
        app.dependency_overrides.clear()


async def _seed_user(db_session: AsyncSession) -> User:
    user = User(
        email=f"sess-{uuid.uuid4().hex[:8]}@pathword.test",
        password_hash=hash_password(_PASSWORD),
        full_name="Session User",
        role="analyst",
        is_active=True,
    )
    db_session.add(user)
    await db_session.flush()
    return user


def _extract_refresh(resp: httpx.Response) -> str | None:
    """Pull the ``pathword_refresh`` value from a response's Set-Cookie header."""
    raw = resp.headers.get("set-cookie", "")
    match = re.search(rf"{_COOKIE}=([^;]+)", raw)
    return match.group(1) if match else None


async def _login(client: httpx.AsyncClient, email: str) -> httpx.Response:
    resp = await client.post("/api/v1/auth/login", json={"email": email, "password": _PASSWORD})
    client.cookies.clear()  # control cookie transmission manually (see module docstring)
    return resp


async def test_login_sets_httponly_refresh_cookie_and_returns_access_only(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    """Login returns the access token in the body and sets the refresh cookie with the
    §13.1 attributes; the refresh token is NEVER in the body."""
    user = await _seed_user(db_session)
    resp = await _login(client, user.email)
    assert resp.status_code == 200, resp.text

    body = resp.json()
    assert "accessToken" in body
    assert "refreshToken" not in body

    set_cookie = resp.headers.get("set-cookie", "").lower()
    assert f"{_COOKIE}=" in set_cookie
    assert "httponly" in set_cookie
    assert "samesite=strict" in set_cookie
    assert "path=/api/v1/auth" in set_cookie
    assert "secure" in set_cookie


async def test_refresh_rotates_and_detects_reuse(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    """A refresh rotates the cookie; replaying the consumed token is reuse → 401 +
    auth.refresh.reuse_detected + full subject revocation (§13.1)."""
    user = await _seed_user(db_session)
    login = await _login(client, user.email)
    c1 = _extract_refresh(login)
    assert c1 is not None

    rotated = await client.post("/api/v1/auth/refresh", headers={"Cookie": f"{_COOKIE}={c1}"})
    assert rotated.status_code == 200, rotated.text
    assert "accessToken" in rotated.json()
    c2 = _extract_refresh(rotated)
    assert c2 is not None and c2 != c1

    # Replay the consumed c1 → reuse detected (theft response): 401 + audit + revoke-all.
    reused = await client.post("/api/v1/auth/refresh", headers={"Cookie": f"{_COOKIE}={c1}"})
    assert reused.status_code == 401, reused.text

    audit = await db_session.scalar(
        select(AuditLog).where(AuditLog.action == "auth.refresh.reuse_detected")
    )
    assert audit is not None
    assert audit.user_id == user.id

    # The freshly-rotated c2 is now also dead — every token for the subject was revoked.
    after = await client.post("/api/v1/auth/refresh", headers={"Cookie": f"{_COOKIE}={c2}"})
    assert after.status_code == 401, after.text


async def test_logout_revokes_access_token_and_clears_cookie(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    """Logout denylists the access jti (so the bearer dies immediately), clears the
    cookie, and writes an auth.logout audit row (§13.1, FR-35)."""
    user = await _seed_user(db_session)
    login = await _login(client, user.email)
    access = login.json()["accessToken"]
    c1 = _extract_refresh(login)
    auth = {"Authorization": f"Bearer {access}"}

    # The access token works before logout.
    me = await client.get("/api/v1/users/me", headers=auth)
    assert me.status_code == 200, me.text

    out = await client.post("/api/v1/auth/logout", headers={**auth, "Cookie": f"{_COOKIE}={c1}"})
    assert out.status_code == 204, out.text
    # The cookie is cleared (Set-Cookie with an expiry in the past / empty value).
    assert _COOKIE in out.headers.get("set-cookie", "")

    # The same access token is now revoked.
    me_after = await client.get("/api/v1/users/me", headers=auth)
    assert me_after.status_code == 401, me_after.text

    audit = await db_session.scalar(select(AuditLog).where(AuditLog.action == "auth.logout"))
    assert audit is not None
    assert audit.user_id == user.id


async def test_login_recovers_after_reuse_revocation(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    """After a theft revocation, the legitimate user logs back in cleanly: login lifts
    the subject revocation and the fresh access token is accepted (§13.1)."""
    user = await _seed_user(db_session)
    login = await _login(client, user.email)
    c1 = _extract_refresh(login)
    assert c1 is not None
    rotated = await client.post("/api/v1/auth/refresh", headers={"Cookie": f"{_COOKIE}={c1}"})
    assert rotated.status_code == 200
    # Trigger the theft response (revoke the subject's refresh tokens).
    reused = await client.post("/api/v1/auth/refresh", headers={"Cookie": f"{_COOKIE}={c1}"})
    assert reused.status_code == 401

    # A fresh login succeeds and its access token works (the revocation was lifted).
    relogin = await _login(client, user.email)
    assert relogin.status_code == 200, relogin.text
    access = relogin.json()["accessToken"]
    me = await client.get("/api/v1/users/me", headers={"Authorization": f"Bearer {access}"})
    assert me.status_code == 200, me.text


async def test_refresh_without_cookie_is_401(client: httpx.AsyncClient) -> None:
    """A refresh with no cookie → 401 (no token to rotate)."""
    resp = await client.post("/api/v1/auth/refresh")
    assert resp.status_code == 401, resp.text
    assert resp.json()["error"]["code"] == "AUTH_TOKEN_INVALID"
