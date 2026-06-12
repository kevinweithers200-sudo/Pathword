"""Unit tests for the §13.6 security pass: JWT secret strength + login limiter."""

from __future__ import annotations

import pytest

from app.core.config import MIN_JWT_SECRET_LENGTH, Settings, ensure_strong_secrets
from app.core.ratelimit import (
    LOGIN_FAILURE_LIMIT,
    clear_login_failures,
    login_is_blocked,
    record_login_failure,
)


class FakeRedis:
    """Minimal in-memory async stand-in for the limiter's Redis surface."""

    def __init__(self) -> None:
        self._store: dict[str, int] = {}

    async def incr(self, name: str) -> int:
        self._store[name] = self._store.get(name, 0) + 1
        return self._store[name]

    async def expire(self, name: str, time: int) -> bool:  # noqa: A002 - redis signature
        return name in self._store

    async def get(self, name: str) -> bytes | None:
        value = self._store.get(name)
        return None if value is None else str(value).encode()

    async def delete(self, *names: str) -> int:
        removed = 0
        for name in names:
            if name in self._store:
                del self._store[name]
                removed += 1
        return removed


def test_ensure_strong_secrets_rejects_short() -> None:
    with pytest.raises(RuntimeError, match="JWT_SECRET must be at least"):
        ensure_strong_secrets(Settings(jwt_secret="x" * (MIN_JWT_SECRET_LENGTH - 1)))


def test_ensure_strong_secrets_accepts_long() -> None:
    # Exactly the minimum length is allowed.
    ensure_strong_secrets(Settings(jwt_secret="x" * MIN_JWT_SECRET_LENGTH))


async def test_login_limiter_blocks_after_threshold() -> None:
    redis = FakeRedis()
    ip = "203.0.113.7"

    assert await login_is_blocked(redis, ip) is False
    for _ in range(LOGIN_FAILURE_LIMIT - 1):
        await record_login_failure(redis, ip)
    # One short of the limit → still allowed.
    assert await login_is_blocked(redis, ip) is False
    # The failure that reaches the limit flips it to blocked.
    await record_login_failure(redis, ip)
    assert await login_is_blocked(redis, ip) is True


async def test_login_limiter_clears_on_success() -> None:
    redis = FakeRedis()
    ip = "203.0.113.8"
    for _ in range(LOGIN_FAILURE_LIMIT):
        await record_login_failure(redis, ip)
    assert await login_is_blocked(redis, ip) is True

    await clear_login_failures(redis, ip)
    assert await login_is_blocked(redis, ip) is False
