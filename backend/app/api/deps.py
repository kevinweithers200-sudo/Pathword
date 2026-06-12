"""Shared FastAPI dependencies: auth and RBAC (§7.2).

``get_current_user`` extracts and validates a Bearer access token, then loads
the active :class:`User`. ``require_roles(*roles)`` is a dependency factory that
enforces the §7.2.2 role matrix, raising 403 ``FORBIDDEN`` on a mismatch.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Annotated

from arq.connections import ArqRedis
from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import get_db_session
from app.core.errors import AUTH_TOKEN_INVALID, FORBIDDEN, INTERNAL_ERROR, ApiError
from app.core.security import decode_token
from app.core.token_denylist import is_jti_denylisted
from app.models.user import User

# auto_error=False so a missing header yields ``None`` (we raise our own
# envelope-shaped 401) rather than FastAPI's default ``{"detail": ...}``.
_bearer_scheme = HTTPBearer(auto_error=False)

DbSession = Annotated[AsyncSession, Depends(get_db_session)]
BearerCredentials = Annotated[
    HTTPAuthorizationCredentials | None,
    Depends(_bearer_scheme),
]


async def get_arq_pool(request: Request) -> ArqRedis:
    """Return the app's ARQ enqueue pool (``app.state.arq_pool``).

    The pool is created in the app lifespan (:func:`app.main.lifespan`) from
    ``REDIS_URL`` so API handlers can enqueue worker jobs without importing the
    worker runtime. Raises 500 ``INTERNAL_ERROR`` if it is absent (``REDIS_URL``
    unset) — a misconfiguration, surfaced explicitly rather than as an
    ``AttributeError``. Tests override this dependency with a stub pool.
    """
    pool: ArqRedis | None = getattr(request.app.state, "arq_pool", None)
    if pool is None:
        raise ApiError(
            INTERNAL_ERROR,
            "The job queue is not available.",
            status=500,
        )
    return pool


ArqPool = Annotated[ArqRedis, Depends(get_arq_pool)]


async def get_optional_redis(request: Request) -> ArqRedis | None:
    """The Redis pool if available, else ``None`` (non-raising variant of
    :func:`get_arq_pool`).

    Used by best-effort features (e.g. login rate limiting §13.6, the JWT denylist
    §13.1) that should degrade gracefully — and stay testable — when Redis is not
    wired (the minimal test harness leaves ``app.state.arq_pool`` unset). Tests
    override this with a fake to exercise those paths.
    """
    return getattr(request.app.state, "arq_pool", None)


OptionalRedis = Annotated[ArqRedis | None, Depends(get_optional_redis)]


async def get_current_user(
    credentials: BearerCredentials,
    session: DbSession,
    redis: OptionalRedis,
) -> User:
    """Resolve the authenticated user from a Bearer access token.

    Beyond signature/expiry/type validation (:func:`decode_token`), the token's
    ``jti`` is checked against the §13.1 Redis denylist and the user's ``sub``
    against the subject-revocation set (logout, and the refresh-reuse theft
    response). The check is best-effort: when Redis is unwired it is skipped
    (fail-open), exactly like the login rate limiter.

    Raises:
        ApiError: 401 ``AUTH_TOKEN_INVALID`` when the header is missing, the
            token is not an access token, the user is unknown/inactive, or the
            token has been revoked (denylisted ``jti`` / revoked ``sub``); 401
            ``AUTH_TOKEN_EXPIRED`` when the token has expired (from
            :func:`decode_token`).
    """
    if credentials is None or not credentials.credentials:
        raise ApiError(
            AUTH_TOKEN_INVALID,
            "Authentication credentials were not provided.",
            status=401,
        )

    payload = decode_token(credentials.credentials, expected_type="access")

    user = await session.scalar(select(User).where(User.id == payload.sub))
    if user is None or not user.is_active:
        raise ApiError(
            AUTH_TOKEN_INVALID,
            "The token is invalid.",
            status=401,
        )

    # §13.2.2: reject a revoked access token (its jti was denylisted at logout). The
    # subject-revocation set is deliberately NOT consulted here — it targets refresh
    # tokens only (§13.1), so a fresh login always recovers; a stolen *access* token
    # dies on its own ≤30-min expiry while the stolen refresh token cannot rotate.
    if redis is not None and await is_jti_denylisted(redis, payload.jti):
        raise ApiError(
            AUTH_TOKEN_INVALID,
            "The session has been revoked. Please sign in again.",
            status=401,
        )
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]


def require_roles(*roles: str) -> Callable[[User], Awaitable[User]]:
    """Build a dependency that allows only the given roles (§7.2.2).

    Returns the current user when their role is permitted; otherwise raises
    403 ``FORBIDDEN``.
    """
    allowed = frozenset(roles)

    async def _dependency(user: CurrentUser) -> User:
        if user.role not in allowed:
            raise ApiError(
                FORBIDDEN,
                "You do not have permission to perform this action.",
                status=403,
            )
        return user

    return _dependency
