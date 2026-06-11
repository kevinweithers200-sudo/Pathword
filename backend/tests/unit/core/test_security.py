"""Unit tests for ``app.core.security`` (§7.2, §13.1).

Pure functions — no database. Covers:

- bcrypt hash/verify round-trip, wrong-password rejection, and the documented
  >72-byte truncation behaviour (hash and verify agree on the 72-byte cut).
- access-token mint -> decode round-trip asserting the ``sub``/``role``/
  ``type``/``jti`` claims (and ``email`` on access tokens).
- expiry: a token minted with a past ``exp`` decodes to the
  ``AUTH_TOKEN_EXPIRED`` :class:`ApiError`.
- type confusion: a refresh token decoded as ``access`` is rejected with
  ``AUTH_TOKEN_INVALID``.
- tamper / malformed tokens are rejected.
- algorithm pinning (§13.1): an ``alg=none`` token and a correctly-HS256-signed
  token under the *wrong* secret are both rejected — these fail if the
  ``algorithms=[HS256]`` pin in ``decode_token`` is ever loosened.
- required-claim hardening: a token with no ``exp`` claim is rejected rather
  than silently decoding to a never-expiring token.
"""

from __future__ import annotations

import base64
import json
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from jose import jwt

from app.core import security
from app.core.config import get_settings
from app.core.errors import AUTH_TOKEN_EXPIRED, AUTH_TOKEN_INVALID, ApiError
from app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    verify_password,
)


def _b64url(data: dict[str, Any]) -> str:
    """Base64url-encode a JSON object with no padding (JWS segment encoding)."""
    raw = json.dumps(data, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


@dataclass
class _FakeUser:
    """Minimal stand-in for ``app.models.user.User`` for token minting.

    ``create_*_token`` only read ``id``, ``role``, and ``email``.
    """

    id: uuid.UUID
    role: str
    email: str


@pytest.fixture
def user() -> _FakeUser:
    return _FakeUser(
        id=uuid.uuid4(),
        role="analyst",
        email="analyst@example.com",
    )


# --- Password hashing ------------------------------------------------------


def test_hash_password_round_trip() -> None:
    hashed = hash_password("correct horse battery staple")
    assert hashed != "correct horse battery staple"
    assert hashed.startswith("$2")  # bcrypt modular crypt prefix
    assert verify_password("correct horse battery staple", hashed) is True


def test_verify_password_rejects_wrong_password() -> None:
    hashed = hash_password("s3cret-pw")
    assert verify_password("not-the-password", hashed) is False


def test_hash_password_is_salted() -> None:
    # Two hashes of the same password differ (random per-hash salt).
    assert hash_password("same-input") != hash_password("same-input")


def test_verify_password_handles_malformed_hash() -> None:
    # A non-bcrypt string must never authenticate (and must not raise).
    assert verify_password("anything", "not-a-real-bcrypt-hash") is False


def test_bcrypt_72_byte_truncation_is_consistent() -> None:
    # bcrypt ignores bytes beyond 72; hash and verify apply the same cut, so a
    # password differing only after byte 72 still verifies.
    base = "a" * 72
    hashed = hash_password(base)
    assert verify_password(base + "EXTRA-IGNORED-TAIL", hashed) is True
    # ...but a difference within the first 72 bytes must fail.
    differs_within_72 = "b" + "a" * 71
    assert verify_password(differs_within_72, hashed) is False


# --- Access / refresh token round-trip -------------------------------------


def test_access_token_round_trip_claims(user: _FakeUser) -> None:
    token = create_access_token(user)  # type: ignore[arg-type]
    payload = decode_token(token, "access")

    assert payload.sub == str(user.id)
    assert payload.role == "analyst"
    assert payload.type == "access"
    assert payload.email == "analyst@example.com"
    # jti is a UUID string.
    uuid.UUID(payload.jti)
    assert payload.exp > 0


def test_refresh_token_round_trip_claims(user: _FakeUser) -> None:
    token = create_refresh_token(user)  # type: ignore[arg-type]
    payload = decode_token(token, "refresh")

    assert payload.sub == str(user.id)
    assert payload.role == "analyst"
    assert payload.type == "refresh"
    # Refresh tokens carry no email (§13.1).
    assert payload.email is None
    uuid.UUID(payload.jti)


def test_role_claim_reflects_user_role() -> None:
    admin = _FakeUser(id=uuid.uuid4(), role="admin", email="admin@example.com")
    payload = decode_token(create_access_token(admin), "access")  # type: ignore[arg-type]
    assert payload.role == "admin"


# --- Expiry ----------------------------------------------------------------


def test_expired_access_token_raises(user: _FakeUser, monkeypatch: pytest.MonkeyPatch) -> None:
    # Mint a token whose exp is already in the past by forcing a negative TTL.
    monkeypatch.setattr(security, "ACCESS_TOKEN_TTL", timedelta(seconds=-1))
    expired = create_access_token(user)  # type: ignore[arg-type]

    with pytest.raises(ApiError) as exc_info:
        decode_token(expired, "access")
    assert exc_info.value.code == AUTH_TOKEN_EXPIRED
    assert exc_info.value.status == 401


# --- Type confusion / tampering --------------------------------------------


def test_refresh_token_rejected_as_access(user: _FakeUser) -> None:
    refresh = create_refresh_token(user)  # type: ignore[arg-type]
    with pytest.raises(ApiError) as exc_info:
        decode_token(refresh, "access")
    assert exc_info.value.code == AUTH_TOKEN_INVALID
    assert exc_info.value.status == 401


def test_access_token_rejected_as_refresh(user: _FakeUser) -> None:
    access = create_access_token(user)  # type: ignore[arg-type]
    with pytest.raises(ApiError) as exc_info:
        decode_token(access, "refresh")
    assert exc_info.value.code == AUTH_TOKEN_INVALID


def test_tampered_token_rejected(user: _FakeUser) -> None:
    token = create_access_token(user)  # type: ignore[arg-type]
    # Corrupt the signature segment.
    head, payload, _sig = token.split(".")
    tampered = f"{head}.{payload}.deadbeefsignature"
    with pytest.raises(ApiError) as exc_info:
        decode_token(tampered, "access")
    assert exc_info.value.code == AUTH_TOKEN_INVALID


def test_garbage_token_rejected() -> None:
    with pytest.raises(ApiError) as exc_info:
        decode_token("not-a-jwt", "access")
    assert exc_info.value.code == AUTH_TOKEN_INVALID


# --- Algorithm pinning (§13.1) ---------------------------------------------


def test_alg_none_token_rejected() -> None:
    """An unsigned ``alg=none`` token is rejected (algorithm-pin defence).

    Crafts a header of ``{"alg":"none","typ":"JWT"}`` with an otherwise-valid
    payload and an empty signature segment. ``decode_token`` pins
    ``algorithms=[HS256]``, so jose refuses the ``none`` alg and raises
    ``AUTH_TOKEN_INVALID``. This test FAILS if the algorithm pin is loosened
    to accept ``none``.
    """
    now = datetime.now(UTC)
    header = {"alg": "none", "typ": "JWT"}
    payload = {
        "sub": str(uuid.uuid4()),
        "role": "analyst",
        "type": "access",
        "jti": str(uuid.uuid4()),
        "exp": int((now + timedelta(minutes=30)).timestamp()),
    }
    # JWS with an empty signature segment (unsigned token).
    token = f"{_b64url(header)}.{_b64url(payload)}."

    with pytest.raises(ApiError) as exc_info:
        decode_token(token, "access")
    assert exc_info.value.code == AUTH_TOKEN_INVALID
    assert exc_info.value.status == 401


def test_token_signed_with_wrong_secret_rejected() -> None:
    """A correctly-HS256-signed token under the WRONG secret is rejected.

    The alg is right (HS256) but the signing key differs from the configured
    ``jwt_secret``, so signature verification fails and ``decode_token`` raises
    ``AUTH_TOKEN_INVALID``. Together with :func:`test_alg_none_token_rejected`
    this proves the decode is hardened against both ``alg=none`` and
    algorithm/secret confusion.
    """
    now = datetime.now(UTC)
    payload = {
        "sub": str(uuid.uuid4()),
        "role": "analyst",
        "type": "access",
        "jti": str(uuid.uuid4()),
        "exp": int((now + timedelta(minutes=30)).timestamp()),
    }
    wrong_secret = get_settings().jwt_secret + "-not-the-real-secret"
    forged = jwt.encode(payload, wrong_secret, algorithm="HS256")

    with pytest.raises(ApiError) as exc_info:
        decode_token(forged, "access")
    assert exc_info.value.code == AUTH_TOKEN_INVALID
    assert exc_info.value.status == 401


# --- Required-claim hardening ----------------------------------------------


def test_token_missing_exp_rejected() -> None:
    """A token with no ``exp`` claim must RAISE, not decode to a forever-token.

    ``decode_token`` passes ``require_exp=True`` to jose, which raises a plain
    ``JWTError`` ("missing required key") for an absent ``exp`` — mapped to
    ``AUTH_TOKEN_INVALID``. Without this hardening the missing claim would
    silently become ``exp=0`` and the token would never be treated as expired.
    """
    secret = get_settings().jwt_secret
    payload = {
        "sub": str(uuid.uuid4()),
        "role": "analyst",
        "type": "access",
        "jti": str(uuid.uuid4()),
        # Deliberately no "exp".
    }
    token = jwt.encode(payload, secret, algorithm="HS256")

    with pytest.raises(ApiError) as exc_info:
        decode_token(token, "access")
    # jose maps a missing required claim to JWTError -> AUTH_TOKEN_INVALID
    # (not AUTH_TOKEN_EXPIRED); assert the code the implementation produces.
    assert exc_info.value.code == AUTH_TOKEN_INVALID
    assert exc_info.value.status == 401
