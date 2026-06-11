"""Auth router: login and refresh (§7.2, §7.4.1).

Login verifies an email/password against the bcrypt hash and returns an
access+refresh pair. Refresh validates a body-borne refresh token and returns a
fresh pair (rotation + Redis denylist + refresh cookie are Phase 6 — §13.1).
Both failures return the §7.1.2 envelope with 401.
"""

from __future__ import annotations

import anyio
from fastapi import APIRouter
from sqlalchemy import select

from app.api.deps import DbSession
from app.core.errors import AUTH_INVALID_CREDENTIALS, AUTH_TOKEN_INVALID, ApiError
from app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    verify_password,
)
from app.models.user import User
from app.schemas.auth import LoginRequest, RefreshRequest, TokenPairResponse

router = APIRouter()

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
async def login(body: LoginRequest, session: DbSession) -> TokenPairResponse:
    """Authenticate by email/password. Uniform 401 on unknown email or bad password."""
    # citext column → case-insensitive equality match.
    user = await session.scalar(select(User).where(User.email == body.email))

    if user is None:
        # Equalize latency for unknown emails (constant-time-ish; §7).
        # Run bcrypt (~200 ms CPU) in a thread so the event loop stays free.
        await anyio.to_thread.run_sync(
            lambda: verify_password(body.password, _DUMMY_HASH)
        )
        raise ApiError(
            AUTH_INVALID_CREDENTIALS,
            "Invalid email or password.",
            status=401,
        )

    # Run bcrypt (~200 ms CPU) in a thread so the event loop stays free.
    ok = await anyio.to_thread.run_sync(
        lambda: user.is_active and verify_password(body.password, user.password_hash)
    )
    if not ok:
        raise ApiError(
            AUTH_INVALID_CREDENTIALS,
            "Invalid email or password.",
            status=401,
        )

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
