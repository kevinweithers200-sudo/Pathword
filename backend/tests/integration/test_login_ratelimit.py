"""Integration test: login rate limiting end-to-end (§13.6).

Drives ``POST /api/v1/auth/login`` through a client whose ``get_optional_redis``
dependency is overridden with an in-memory fake, so the limiter runs without a
real Redis. After ``LOGIN_FAILURE_LIMIT`` failures the next attempt — even with
the correct password — gets ``429``.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator

import httpx
import pytest
import pytest_asyncio
from httpx import ASGITransport
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_optional_redis
from app.core.db import get_db_session
from app.core.ratelimit import LOGIN_FAILURE_LIMIT
from app.core.security import hash_password
from app.main import create_app
from app.models.user import User

pytestmark = pytest.mark.integration

_PASSWORD = "CorrectHorse!42"


class _FakeRedis:
    def __init__(self) -> None:
        self._store: dict[str, int] = {}

    async def incr(self, name: str) -> int:
        self._store[name] = self._store.get(name, 0) + 1
        return self._store[name]

    async def expire(self, name: str, time: int) -> bool:  # noqa: A002
        return name in self._store

    async def get(self, name: str) -> bytes | None:
        value = self._store.get(name)
        return None if value is None else str(value).encode()

    async def delete(self, *names: str) -> int:
        removed = 0
        for name in names:
            removed += int(self._store.pop(name, None) is not None)
        return removed


@pytest_asyncio.fixture(name="rl_client", loop_scope="session")
async def _rl_client(db_session: AsyncSession) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app()
    shared_redis = _FakeRedis()  # one instance so the counter persists across requests

    async def _override_db() -> AsyncIterator[AsyncSession]:
        yield db_session

    async def _override_redis() -> _FakeRedis:
        return shared_redis

    app.dependency_overrides[get_db_session] = _override_db
    app.dependency_overrides[get_optional_redis] = _override_redis
    try:
        async with httpx.AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            yield client
    finally:
        app.dependency_overrides.clear()


async def test_login_blocks_after_repeated_failures(
    db_session: AsyncSession, rl_client: httpx.AsyncClient
) -> None:
    email = f"rl-{uuid.uuid4().hex[:8]}@pathword.test"
    db_session.add(
        User(
            email=email,
            password_hash=hash_password(_PASSWORD),
            full_name="Rate Limited",
            role="analyst",
            is_active=True,
        )
    )
    await db_session.flush()

    # LOGIN_FAILURE_LIMIT bad-password attempts all return 401.
    for _ in range(LOGIN_FAILURE_LIMIT):
        resp = await rl_client.post(
            "/api/v1/auth/login", json={"email": email, "password": "wrong"}
        )
        assert resp.status_code == 401

    # The next attempt is blocked (429) even with the CORRECT password.
    blocked = await rl_client.post(
        "/api/v1/auth/login", json={"email": email, "password": _PASSWORD}
    )
    assert blocked.status_code == 429
    assert blocked.json()["error"]["code"] == "AUTH_RATE_LIMITED"
