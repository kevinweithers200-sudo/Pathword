"""Login rate limiting (§13.6) — a Redis fixed-window failed-login counter.

Best-effort and fail-open: if Redis is unavailable the caller skips limiting
rather than locking everyone out. Keyed by client IP; counts only FAILED logins
within a rolling window, and resets on a successful login so a legitimate user
who finally types the right password is not penalised.
"""

from __future__ import annotations

from typing import Any

# Block further attempts once this many failures accrue within the window.
LOGIN_FAILURE_LIMIT = 6
# The window over which failures are counted (seconds). The key TTL is set on the
# first failure, so the counter naturally expires after a quiet period.
LOGIN_FAILURE_WINDOW_SECONDS = 300

# ``redis`` is typed ``Any`` (rather than a Protocol) because the concrete
# ``ArqRedis`` / ``redis.asyncio`` client signatures are broader than the four
# coroutines used here (``incr`` / ``expire`` / ``get`` / ``delete``) and would
# not satisfy a strict structural Protocol under mypy. Tests pass an in-memory fake.


def _key(ip: str) -> str:
    return f"login_fail:{ip}"


async def login_is_blocked(redis: Any, ip: str) -> bool:
    """True once failures within the window reach :data:`LOGIN_FAILURE_LIMIT`."""
    raw = await redis.get(_key(ip))
    if raw is None:
        return False
    try:
        return int(raw) >= LOGIN_FAILURE_LIMIT
    except (TypeError, ValueError):
        return False


async def record_login_failure(redis: Any, ip: str) -> int:
    """Increment the failure counter, setting the window TTL on the first failure."""
    key = _key(ip)
    count = int(await redis.incr(key))
    if count == 1:
        await redis.expire(key, LOGIN_FAILURE_WINDOW_SECONDS)
    return count


async def clear_login_failures(redis: Any, ip: str) -> None:
    """Reset the counter after a successful login."""
    await redis.delete(_key(ip))
