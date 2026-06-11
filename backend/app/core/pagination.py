"""Cursor (keyset) pagination helpers and the shared list envelope (§7.1.1).

A cursor is an **opaque, signed** base64url token wrapping the keyset values of
the last returned row, e.g. for a list sorted by ``(started_at DESC, id DESC)``
the keyset is ``[started_at_iso, id_str]``. The token is::

    base64url(json_payload) + "." + base64url(hmac_sha256(json_payload, JWT_SECRET))

so a client cannot forge an arbitrary keyset position (the §7.1.1 "signed with
JWT_SECRET" rule). A bad signature / decode raises :class:`ApiError`
``INVALID_CURSOR`` (400, §7.1.2).

The list envelope (`items`, `nextCursor`, `hasMore`) is the single shape every
cursor-paginated endpoint returns (§7.1.1). ``nextCursor`` is ``null`` and
``hasMore`` is ``false`` on the final page.

The keyset-query helper here is generic over a 2-column ``(sort_col, id_col)``
keyset sorted DESC, which is the shape every MVP list endpoint uses (§7.1).
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
from typing import Any

from pydantic import Field

from app.core.config import get_settings
from app.core.errors import INVALID_CURSOR, ApiError
from app.schemas.common import ApiModel

# Default and max page sizes (§7.1, "default limit=25, max 100").
DEFAULT_LIMIT = 25
MAX_LIMIT = 100


def _b64url_encode(raw: bytes) -> str:
    """URL-safe base64 without padding."""
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(token: str) -> bytes:
    """Decode URL-safe base64, restoring stripped padding."""
    padding = "=" * (-len(token) % 4)
    return base64.urlsafe_b64decode(token + padding)


def _sign(payload: bytes) -> bytes:
    """HMAC-SHA256 of ``payload`` keyed by ``JWT_SECRET`` (§7.1.1 cursor signing)."""
    secret = get_settings().jwt_secret.encode("utf-8")
    return hmac.new(secret, payload, hashlib.sha256).digest()


def encode_cursor(keyset: list[Any]) -> str:
    """Encode a keyset list into a signed, opaque cursor token (§7.1.1).

    ``keyset`` is the JSON-serializable keyset of the last returned row (e.g.
    ``[started_at_iso, id_str]``). The returned token is
    ``b64url(payload).b64url(hmac(payload))``.
    """
    payload = json.dumps(keyset, separators=(",", ":")).encode("utf-8")
    return f"{_b64url_encode(payload)}.{_b64url_encode(_sign(payload))}"


def decode_cursor(cursor: str) -> list[Any]:
    """Verify a cursor's signature and return its keyset list (§7.1.1).

    Raises:
        ApiError: 400 ``INVALID_CURSOR`` if the token is malformed or its HMAC
            signature does not verify (§7.1.2).
    """
    try:
        payload_b64, sig_b64 = cursor.split(".", 1)
        payload = _b64url_decode(payload_b64)
        signature = _b64url_decode(sig_b64)
    except (ValueError, binascii.Error) as exc:
        raise ApiError(INVALID_CURSOR, "The cursor is invalid.", status=400) from exc

    if not hmac.compare_digest(signature, _sign(payload)):
        raise ApiError(INVALID_CURSOR, "The cursor is invalid.", status=400)

    try:
        keyset = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ApiError(INVALID_CURSOR, "The cursor is invalid.", status=400) from exc
    if not isinstance(keyset, list):
        raise ApiError(INVALID_CURSOR, "The cursor is invalid.", status=400)
    return keyset


def clamp_limit(limit: int | None) -> int:
    """Clamp a requested page size into ``[1, MAX_LIMIT]`` (default ``DEFAULT_LIMIT``)."""
    if limit is None:
        return DEFAULT_LIMIT
    return max(1, min(limit, MAX_LIMIT))


class CursorPage[ItemT](ApiModel):
    """The §7.1.1 list envelope: ``{items, nextCursor, hasMore}``."""

    items: list[ItemT]
    next_cursor: str | None = Field(default=None)
    has_more: bool = False
