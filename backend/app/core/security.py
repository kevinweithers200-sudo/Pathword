"""Password hashing and JWT encode/decode (§7.2, §13.1).

Pure, dependency-injection-free functions:

- ``hash_password`` / ``verify_password`` — bcrypt cost 12 via the raw ``bcrypt``
  package (no passlib).
- ``create_access_token`` / ``create_refresh_token`` — HS256 JWTs via
  ``python-jose`` with the §13.1 claim set.
- ``decode_token`` — verifies signature/expiry/type, returning a
  :class:`TokenPayload`, and raising :class:`ApiError` on any failure.

Token lifetimes and the signing secret come from :class:`Settings`.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Literal

import bcrypt
from jose import JWTError, jwt
from jose.exceptions import ExpiredSignatureError

from app.core.config import get_settings
from app.core.errors import AUTH_TOKEN_EXPIRED, AUTH_TOKEN_INVALID, ApiError

if TYPE_CHECKING:
    from app.models.user import User

# §13.1: HS256 symmetric signing; bcrypt cost factor 12.
_ALGORITHM = "HS256"
_BCRYPT_ROUNDS = 12
ACCESS_TOKEN_TTL = timedelta(minutes=30)
REFRESH_TOKEN_TTL = timedelta(days=7)

TokenType = Literal["access", "refresh"]


@dataclass(frozen=True, slots=True)
class TokenPayload:
    """Decoded, validated JWT claims (§13.1)."""

    sub: str
    role: str
    type: TokenType
    jti: str
    exp: int
    email: str | None = None


# --- Password hashing ------------------------------------------------------


def hash_password(password: str) -> str:
    """Hash a plaintext password with bcrypt (cost 12). Returns the UTF-8 hash."""
    # bcrypt 5.x raises ValueError for inputs > 72 bytes; truncate to keep
    # hash/verify consistent (standard bcrypt behaviour — bytes beyond 72 are ignored).
    pw_bytes = password.encode("utf-8")[:72]
    salt = bcrypt.gensalt(rounds=_BCRYPT_ROUNDS)
    digest = bcrypt.hashpw(pw_bytes, salt)
    return digest.decode("utf-8")


def verify_password(plain: str, hashed: str) -> bool:
    """Constant-time compare a plaintext password against a bcrypt hash."""
    # bcrypt 5.x raises ValueError for inputs > 72 bytes; truncate to keep
    # hash/verify consistent (standard bcrypt behaviour — bytes beyond 72 are ignored).
    pw_bytes = plain.encode("utf-8")[:72]
    try:
        return bcrypt.checkpw(pw_bytes, hashed.encode("utf-8"))
    except (ValueError, TypeError):
        # Malformed stored hash — never authenticate.
        return False


# --- JWT mint / verify -----------------------------------------------------


def _encode(claims: dict[str, Any]) -> str:
    settings = get_settings()
    token: str = jwt.encode(claims, settings.jwt_secret, algorithm=_ALGORITHM)
    return token


def _base_claims(user: User, token_type: TokenType, ttl: timedelta) -> dict[str, Any]:
    now = datetime.now(UTC)
    return {
        "sub": str(user.id),
        "role": user.role,
        "type": token_type,
        "jti": str(uuid.uuid4()),
        "iat": int(now.timestamp()),
        "exp": int((now + ttl).timestamp()),
    }


def create_access_token(user: User) -> str:
    """Mint a 30-minute HS256 access token (carries ``email``; §13.1)."""
    claims = _base_claims(user, "access", ACCESS_TOKEN_TTL)
    claims["email"] = user.email
    return _encode(claims)


def create_refresh_token(user: User) -> str:
    """Mint a 7-day HS256 refresh token (no ``email``; §13.1)."""
    claims = _base_claims(user, "refresh", REFRESH_TOKEN_TTL)
    return _encode(claims)


def decode_token(token: str, expected_type: TokenType) -> TokenPayload:
    """Verify a JWT's signature, expiry, and ``type``.

    Args:
        token: The raw JWT string.
        expected_type: ``"access"`` or ``"refresh"`` — a mismatch is rejected.

    Returns:
        The validated :class:`TokenPayload`.

    Raises:
        ApiError: 401 ``AUTH_TOKEN_EXPIRED`` if the token is expired, or
            401 ``AUTH_TOKEN_INVALID`` for any other validation failure
            (bad signature, malformed, missing claim, or wrong ``type``).
    """
    settings = get_settings()
    try:
        # ``algorithms=[_ALGORITHM]`` pins HS256 — this is the load-bearing
        # defence against ``alg=none`` and algorithm-confusion attacks; do not
        # loosen it. ``require_*`` forces ``exp``/``sub`` to be present so a
        # token missing ``exp`` is rejected outright rather than silently
        # decoding to a never-expiring token. (python-jose has no list-form
        # ``require``; it uses these per-claim flags — ``type`` is not a
        # registered claim, so it is enforced manually below.)
        claims = jwt.decode(
            token,
            settings.jwt_secret,
            algorithms=[_ALGORITHM],
            options={"require_exp": True, "require_sub": True},
        )
    except ExpiredSignatureError as exc:
        raise ApiError(
            AUTH_TOKEN_EXPIRED,
            "The access token has expired.",
            status=401,
        ) from exc
    except JWTError as exc:
        raise ApiError(
            AUTH_TOKEN_INVALID,
            "The token is invalid.",
            status=401,
        ) from exc

    token_type = claims.get("type")
    sub = claims.get("sub")
    role = claims.get("role")
    jti = claims.get("jti")
    exp = claims.get("exp")
    if token_type != expected_type or not (
        isinstance(sub, str) and isinstance(role, str) and isinstance(jti, str)
    ):
        raise ApiError(
            AUTH_TOKEN_INVALID,
            "The token is invalid.",
            status=401,
        )

    return TokenPayload(
        sub=sub,
        role=role,
        type=token_type,
        jti=jti,
        exp=int(exp) if exp is not None else 0,
        email=claims.get("email"),
    )
