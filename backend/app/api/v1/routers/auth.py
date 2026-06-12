"""Auth router: login, refresh (rotation), and logout (§7.2, §7.4.1, §13.1).

Token transport (§13.1): the **access token** is returned in the JSON body and held
in memory by the SPA; the **refresh token** rides an ``httpOnly; Secure; SameSite=Strict``
cookie (``pathword_refresh``, ``Path=/api/v1/auth``) set by the backend on login and on
every rotation — invisible to JavaScript. ``/auth/refresh`` and ``/auth/logout`` read it
from that cookie.

Refresh rotation (§13.1): each ``/auth/refresh`` consumes the presented refresh token
(its ``jti`` goes on the Redis denylist for the token's remaining lifetime) and issues a
fresh pair. Replaying a consumed refresh token is treated as theft: every token for that
``sub`` is revoked and an ``auth.refresh.reuse_detected`` row is written. The denylist is
best-effort (fail-open) when Redis is unwired, like the login rate limiter.
"""

from __future__ import annotations

import uuid

import anyio
from fastapi import APIRouter, Request, Response, status
from sqlalchemy import select

from app.api.deps import BearerCredentials, CurrentUser, DbSession, OptionalRedis
from app.core.config import get_settings
from app.core.errors import (
    AUTH_INVALID_CREDENTIALS,
    AUTH_RATE_LIMITED,
    AUTH_TOKEN_INVALID,
    ApiError,
)
from app.core.ratelimit import clear_login_failures, login_is_blocked, record_login_failure
from app.core.security import (
    REFRESH_TOKEN_TTL,
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    verify_password,
)
from app.core.token_denylist import (
    clear_subject_revocation,
    denylist_jti,
    is_jti_denylisted,
    is_subject_revoked,
    revoke_subject,
    ttl_from_exp,
)
from app.models.user import User
from app.schemas.auth import AccessTokenResponse, LoginRequest
from app.services.audit_service import record_audit

router = APIRouter()

# §13.1: the durable refresh credential rides this httpOnly cookie, scoped to the
# /auth endpoints that read it so it is never attached to ordinary API requests.
_REFRESH_COOKIE_NAME = "pathword_refresh"
_REFRESH_COOKIE_PATH = "/api/v1/auth"
_REFRESH_TTL_SECONDS = int(REFRESH_TOKEN_TTL.total_seconds())


def _client_ip(request: Request) -> str:
    """The caller's IP — first ``X-Forwarded-For`` hop if proxied, else the peer."""
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _set_refresh_cookie(response: Response, token: str) -> None:
    """Set the rotating refresh cookie (§13.1: httpOnly, Secure, SameSite=Strict)."""
    response.set_cookie(
        key=_REFRESH_COOKIE_NAME,
        value=token,
        max_age=_REFRESH_TTL_SECONDS,
        httponly=True,
        secure=get_settings().cookie_secure,
        samesite="strict",
        path=_REFRESH_COOKIE_PATH,
    )


def _clear_refresh_cookie(response: Response) -> None:
    """Delete the refresh cookie (logout, or after a rejected/reused token)."""
    response.delete_cookie(key=_REFRESH_COOKIE_NAME, path=_REFRESH_COOKIE_PATH)


# Pre-computed dummy hash: verified against on unknown-email logins so the
# bcrypt cost is paid regardless, defeating timing-based user enumeration (§7).
_DUMMY_HASH = hash_password("pathword-timing-equalizer")


@router.post(
    "/login",
    summary="Exchange email/password for an access token (+ refresh cookie)",
    response_model=AccessTokenResponse,
)
async def login(
    body: LoginRequest,
    session: DbSession,
    request: Request,
    response: Response,
    redis: OptionalRedis,
) -> AccessTokenResponse:
    """Authenticate by email/password. Uniform 401 on unknown email or bad password.

    On success the access token is returned in the body and the refresh token is set
    as the ``pathword_refresh`` httpOnly cookie (§13.1). Rate-limited per client IP
    (§13.6): after ``LOGIN_FAILURE_LIMIT`` failures in the window further attempts get
    ``429`` until the counter expires; a success clears it. Every credential check is
    audited (§13.4) — a failure records the attempted email, never the password.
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
        await anyio.to_thread.run_sync(lambda: verify_password(body.password, _DUMMY_HASH))
        raise await _fail(None)

    ok = await anyio.to_thread.run_sync(
        lambda: user.is_active and verify_password(body.password, user.password_hash)
    )
    if not ok:
        raise await _fail(user.id)

    if redis is not None:
        await clear_login_failures(redis, ip)
        # A successful credential check means the legitimate user is back: lift any
        # theft-triggered subject revocation so this fresh session is not blocked (§13.1).
        await clear_subject_revocation(redis, str(user.id))
    _set_refresh_cookie(response, create_refresh_token(user))
    record_audit(
        session,
        action="auth.login.success",
        resource_type="user",
        user_id=user.id,
        detail={"ip": ip, "user_agent": user_agent},
    )
    await session.commit()
    return AccessTokenResponse(access_token=create_access_token(user))


@router.post(
    "/refresh",
    summary="Rotate the refresh cookie and mint a new access token",
    response_model=AccessTokenResponse,
)
async def refresh(
    request: Request,
    response: Response,
    session: DbSession,
    redis: OptionalRedis,
) -> AccessTokenResponse:
    """Rotate the refresh token (read from the cookie) and issue a new access token (§13.1).

    The presented refresh ``jti`` is denylisted (consumed) and a fresh pair is issued.
    Replaying a consumed token → theft: all of the user's tokens are revoked, an
    ``auth.refresh.reuse_detected`` row is written, and the cookie is cleared (401). A
    revoked subject or an invalid/expired/missing cookie also returns 401. The denylist
    checks are skipped (fail-open) when Redis is unwired.
    """
    raw = request.cookies.get(_REFRESH_COOKIE_NAME)
    if not raw:
        raise ApiError(AUTH_TOKEN_INVALID, "No refresh token was provided.", status=401)

    payload = decode_token(raw, expected_type="refresh")

    if redis is not None:
        if await is_subject_revoked(redis, payload.sub):
            _clear_refresh_cookie(response)
            raise ApiError(AUTH_TOKEN_INVALID, "The session has been revoked.", status=401)
        if await is_jti_denylisted(redis, payload.jti):
            # Reuse of an already-rotated refresh token → treat as theft (§13.1).
            await revoke_subject(redis, payload.sub, _REFRESH_TTL_SECONDS)
            record_audit(
                session,
                action="auth.refresh.reuse_detected",
                resource_type="user",
                user_id=uuid.UUID(payload.sub),
                detail={"jti": payload.jti, "ip": _client_ip(request)},
            )
            await session.commit()
            _clear_refresh_cookie(response)
            raise ApiError(
                AUTH_TOKEN_INVALID,
                "Refresh token reuse detected; the session has been revoked.",
                status=401,
            )

    user = await session.scalar(select(User).where(User.id == payload.sub))
    if user is None or not user.is_active:
        _clear_refresh_cookie(response)
        raise ApiError(AUTH_TOKEN_INVALID, "The token is invalid.", status=401)

    # Consume the presented refresh token, then issue + set a fresh one (rotation).
    if redis is not None:
        await denylist_jti(redis, payload.jti, ttl_from_exp(payload.exp))
    _set_refresh_cookie(response, create_refresh_token(user))
    return AccessTokenResponse(access_token=create_access_token(user))


@router.post(
    "/logout",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Revoke the current session (any authenticated role)",
)
async def logout(
    request: Request,
    session: DbSession,
    user: CurrentUser,
    credentials: BearerCredentials,
    redis: OptionalRedis,
) -> Response:
    """Revoke the caller's session (§13.1): denylist the access + refresh ``jti`` and
    clear the cookie. Returns ``204``. Best-effort denylisting (fail-open without Redis);
    the cookie is always cleared and the action is audited (``auth.logout``, FR-35)."""
    resp = Response(status_code=status.HTTP_204_NO_CONTENT)

    if redis is not None:
        if credentials is not None and credentials.credentials:
            try:
                access = decode_token(credentials.credentials, expected_type="access")
                await denylist_jti(redis, access.jti, ttl_from_exp(access.exp))
            except ApiError:
                pass  # already-invalid access token: nothing to revoke.
        raw = request.cookies.get(_REFRESH_COOKIE_NAME)
        if raw:
            try:
                refresh_payload = decode_token(raw, expected_type="refresh")
                await denylist_jti(redis, refresh_payload.jti, ttl_from_exp(refresh_payload.exp))
            except ApiError:
                pass  # already-invalid refresh cookie: nothing to revoke.

    _clear_refresh_cookie(resp)
    record_audit(
        session,
        action="auth.logout",
        resource_type="user",
        user_id=user.id,
        detail={"ip": _client_ip(request)},
    )
    await session.commit()
    return resp
