"""Auth request/response schemas (§7.4.1, §7.2).

All inherit :class:`ApiModel`, so they accept snake_case field names internally
and serialize to camelCase on the wire (``accessToken``, ``refreshToken``,
``tokenType``, ``fullName``, ``createdAt``).
"""

from __future__ import annotations

import uuid
from datetime import datetime

from app.schemas.common import ApiModel


class LoginRequest(ApiModel):
    """``POST /auth/login`` body."""

    email: str
    password: str


class UserMeResponse(ApiModel):
    """Current-user profile (§7.4.1 ``user`` object, ``GET /users/me``)."""

    id: uuid.UUID
    email: str
    full_name: str
    role: str
    created_at: datetime


class AccessTokenResponse(ApiModel):
    """``POST /auth/login`` and ``POST /auth/refresh`` success body (§13.1).

    Carries the **access token only**: the refresh token rides an httpOnly
    ``pathword_refresh`` cookie (set/rotated by the backend, invisible to JS), so
    it is deliberately absent from the JSON body.
    """

    access_token: str
    token_type: str = "bearer"
