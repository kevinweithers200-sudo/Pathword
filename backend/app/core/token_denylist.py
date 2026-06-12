"""JWT denylist for logout + refresh-rotation reuse detection (§13.1).

Redis-backed, best-effort and **fail-open** (like the login rate limiter, §13.6):
when Redis is unavailable the checks skip rather than locking everyone out. Two
key spaces:

- ``denylist:jti:{jti}`` — revoke a SINGLE token: a consumed/rotated refresh jti
  (so replaying it is caught as reuse), or an access jti at logout.
- ``denylist:sub:{sub}`` — revoke ALL of a user's refresh tokens at once: the
  theft response when a rotated refresh token is replayed.

Every key carries a TTL equal to the revoked token's remaining lifetime, so the
denylist self-prunes and never grows without bound. ``redis`` is typed ``Any`` for
the same reason as :mod:`app.core.ratelimit` — the concrete client's surface is
broader than the ``get`` / ``set`` used here, and tests pass an in-memory fake.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any


def _jti_key(jti: str) -> str:
    return f"denylist:jti:{jti}"


def _sub_key(sub: str) -> str:
    return f"denylist:sub:{sub}"


def ttl_from_exp(exp: int) -> int:
    """Seconds until ``exp`` (a unix timestamp), floored at 1.

    The key's TTL is the token's remaining lifetime: once the token would expire
    on its own there is nothing left to revoke, so the denylist entry can go too.
    """
    remaining = exp - int(datetime.now(UTC).timestamp())
    return max(1, remaining)


async def denylist_jti(redis: Any, jti: str, ttl_seconds: int) -> None:
    """Revoke a single token by its ``jti`` for ``ttl_seconds``."""
    await redis.set(_jti_key(jti), "1", ex=max(1, ttl_seconds))


async def is_jti_denylisted(redis: Any, jti: str) -> bool:
    """True if this ``jti`` has been revoked (logout / consumed refresh)."""
    return await redis.get(_jti_key(jti)) is not None


async def revoke_subject(redis: Any, sub: str, ttl_seconds: int) -> None:
    """Revoke all of a user's REFRESH tokens for ``ttl_seconds`` (refresh-reuse theft
    response, §13.1). Checked only on ``/auth/refresh`` — it stops a stolen refresh
    token from rotating; a fresh **login** lifts it (the legitimate user re-authenticated)."""
    await redis.set(_sub_key(sub), "1", ex=max(1, ttl_seconds))


async def is_subject_revoked(redis: Any, sub: str) -> bool:
    """True if this ``sub``'s refresh tokens have been revoked (theft response)."""
    return await redis.get(_sub_key(sub)) is not None


async def clear_subject_revocation(redis: Any, sub: str) -> None:
    """Lift a subject revocation — called on a successful login so the legitimate
    user recovers immediately after a theft-triggered revoke (§13.1)."""
    await redis.delete(_sub_key(sub))
