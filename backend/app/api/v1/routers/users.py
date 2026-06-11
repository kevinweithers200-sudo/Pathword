"""Users router: current-user profile (§7.4.1, endpoint #5)."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.deps import CurrentUser
from app.schemas.auth import UserMeResponse

router = APIRouter()


@router.get(
    "/me",
    summary="Current user profile and role",
    response_model=UserMeResponse,
)
async def read_current_user(user: CurrentUser) -> UserMeResponse:
    """Return the authenticated user's profile (any authenticated role)."""
    return UserMeResponse.model_validate(user)
