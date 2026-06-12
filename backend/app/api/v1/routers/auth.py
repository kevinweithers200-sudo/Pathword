"""Auth router: login and refresh (§7.2, §7.4.1).

Login verifies an email/password against the bcrypt hash and returns an
access+refresh pair. Refresh validates a body-borne refresh token and returns a
fresh pair (rotation + Redis denylist + refresh cookie are Phase 6 — §13.1).
Both failures return the §7.1.2 envelope with 401.
"""

from __future__ import annotations

import uuid

import anyio
from fastapi import APIRouter, Request
from sqlalchemy import select

from app.api.deps import DbSession, OptionalRedis
from app.core.errors import (
    AUTH_INVALID_CREDENTIALS,
    AUTH_RATE_LIMITED,
    AUTH_TOKEN_INVALID,
    ApiError,
)
from app.core.ratelimit import clear_login_failures, login_is_blocked, record_login_failure
from app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    verify_password,
)
from app.models.user import User
from app.schemas.auth import LoginRequest, RefreshRequest, TokenPairResponse
from app.services.audit_service import record_audit

router = APIRouter()


def _client_ip(request: Request) -> str:
    """The caller's IP — first ``X-Forwarded-For`` hop if proxied, else the peer."""
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


# Pre-computed dummy hash: verified against on unknown-email logins so the
# bcrypt cost is paid regardless, defeating timing-based user enumeration (§7).
_DUMMY_HASH = hash_password("pathword-timing-equalizer")


def _token_pair(user: User) -> TokenPairResponse:
    return TokenPairResponse(
        access_token=create_access_token(user),
        refresh_token=create_refresh_token(user),
    )


@router.post(
    "/login",
    summary="Exchange email/password for access + refresh JWTs",
    response_model=TokenPairResponse,
)
async def login(
    body: LoginRequest,
    session: DbSession,
    request: Request,
    redis: OptionalRedis,
) -> TokenPairResponse:
    """Authenticate by email/password. Uniform 401 on unknown email or bad password.

    Rate-limited per client IP (§13.6): after ``LOGIN_FAILURE_LIMIT`` failures in
    the window further attempts get ``429`` until the counter expires; a success
    clears the counter. Best-effort — skipped if Redis is unavailable.

    Every credential check is audited (§13.4): a success writes ``auth.login.success``
    and a bad email/password writes ``auth.login.failure`` (with the attempted email,
    never the password) — both committed before the response/raise. The pre-emptive
    ``429`` throttle is not itself a credential check, so it is not audited.
    """
    ip = _client_ip(request)
    user_agent = request.headers.get("user-agent")
    if redis is not None and await login_is_blocked(redis, ip):
        raise ApiError(
            AUTH_RATE_LIMITED,
            "Too many failed login attempts. Please wait and try again.",
            status=429,
        )

    async def _fail(user_id: uuid.UUID | None) -> ApiError:
        if redis is not None:
            await record_login_failure(redis, ip)
        record_audit(
            session,
            action="auth.login.failure",
            resource_type="user",
            user_id=user_id,
            detail={"ip": ip, "user_agent": user_agent, "email": body.email},
        )
        await session.commit()
        return ApiError(AUTH_INVALID_CREDENTIALS, "Invalid email or password.", status=401)

    # citext column → case-insensitive equality match.
    user = await session.scalar(select(User).where(User.email == body.email))

    if user is None:
        # Equalize latency for unknown emails (constant-time-ish; §7).
        # Run bcrypt (~200 ms CPU) in a thread so the event loop stays free.
        await anyio.to_thread.run_sync(lambda: verify_password(body.password, _DUMMY_HASH))
        raise await _fail(None)

    # Run bcrypt (~200 ms CPU) in a thread so the event loop stays free.
    ok = await anyio.to_thread.run_sync(
        lambda: user.is_active and verify_password(body.password, user.password_hash)
    )
    if not ok:
        raise await _fail(user.id)

    if redis is not None:
        await clear_login_failures(redis, ip)
    record_audit(
        session,
        action="auth.login.success",
        resource_type="user",
        user_id=user.id,
        detail={"ip": ip, "user_agent": user_agent},
    )
    await session.commit()
    return _token_pair(user)


@router.post(
    "/refresh",
    summary="Rotate refresh token, mint new access token",
    response_model=TokenPairResponse,
)
async def refresh(body: RefreshRequest, session: DbSession) -> TokenPairResponse:
    """Validate a refresh-type token and issue a fresh access+refresh pair."""
    payload = decode_token(body.refresh_token, expected_type="refresh")

    user = await session.scalar(select(User).where(User.id == payload.sub))
    if user is None or not user.is_active:
        raise ApiError(
            AUTH_TOKEN_INVALID,
            "The token is invalid.",
            status=401,
        )

    return _token_pair(user)
