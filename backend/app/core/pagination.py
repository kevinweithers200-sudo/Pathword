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

Caveat for P3+ reuse: keyset pagination requires a **NON-NULL** sort column.
Here the sort column is ``ingestion_runs.started_at`` (NOT NULL, server-default
``now()``), so the ``(started_at, id)`` ordering is total and the resume
predicate is well-defined. A nullable sort column would make ``NULL`` rows sort
ambiguously and break the strict "resume after this keyset" comparison — any
P3+ list endpoint that clones this must sort on a non-null column (or coalesce).
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import uuid
from datetime import datetime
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


def decode_keyset(cursor: str) -> tuple[datetime, uuid.UUID]:
    """Decode + **structurally validate** a ``(timestamp, uuid)`` keyset cursor.

    This is the common keyset shape for every MVP list endpoint: a list sorted
    ``(sort_col DESC, id DESC)`` whose cursor payload is ``[sort_col_iso, id_str]``.
    It first verifies the signature/encoding via :func:`decode_cursor`, then parses
    the two parts (``datetime.fromisoformat`` + ``uuid.UUID``) **here**, behind the
    same ``INVALID_CURSOR`` guard — so a validly-signed-but-wrong-shape cursor
    (wrong arity, non-ISO timestamp, non-UUID id) raises a clean 400 instead of
    surfacing an ``IndexError``/``ValueError`` as a 500 in the caller.

    Why this lives in the helper (§7.1.1, P3+ reuse): all list endpoints share one
    ``JWT_SECRET``, so a cursor minted by ``/runs`` is *validly signed* when replayed
    against ``/documents`` or ``/events`` — only its shape differs. Keeping the
    structural parse here means the whole "malformed/tampered cursor → 400" contract
    is enforced in one place; routers call this and never touch raw keyset parts.

    Args:
        cursor: The opaque signed cursor token.

    Returns:
        The validated ``(timestamp, id)`` pair to use in the keyset resume predicate.

    Raises:
        ApiError: 400 ``INVALID_CURSOR`` if the token is malformed, its HMAC does
            not verify, or its payload is not exactly ``[iso_datetime, uuid]``.
    """
    keyset = decode_cursor(cursor)
    try:
        if len(keyset) != 2:
            raise ValueError("keyset must have exactly two parts")
        last_sort = datetime.fromisoformat(keyset[0])
        last_id = uuid.UUID(keyset[1])
    except (ValueError, TypeError, AttributeError) as exc:
        raise ApiError(INVALID_CURSOR, "The cursor is invalid.", status=400) from exc
    return last_sort, last_id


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
