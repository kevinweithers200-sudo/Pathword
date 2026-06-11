"""``/api/v1/briefings`` — list briefings + latest-per-persona (§7.6 / §4.3)."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Query
from sqlalchemy import select

from app.api.deps import CurrentUser, DbSession
from app.core.errors import ApiError
from app.core.pagination import CursorPage, clamp_limit, decode_keyset, encode_cursor
from app.models.briefing import Briefing
from app.schemas.reads import BriefingResponse

router = APIRouter()

BRIEFING_NOT_FOUND = "BRIEFING_NOT_FOUND"

# Admins read the analyst variant (§4.3); everyone else their own role's variant.
_ROLE_TO_PERSONA = {
    "analyst": "analyst",
    "product_manager": "product_manager",
    "executive": "executive",
    "admin": "analyst",
}


def _to_response(b: Briefing) -> BriefingResponse:
    return BriefingResponse(
        id=b.id,
        briefing_date=b.briefing_date,
        persona=b.persona,
        title=b.title,
        body_markdown=b.body_markdown,
        stats=b.stats,
        created_at=b.created_at,
    )


@router.get("", response_model=CursorPage[BriefingResponse], summary="List briefings, newest first")
async def list_briefings(
    session: DbSession,
    _user: CurrentUser,
    cursor: str | None = Query(default=None),
    limit: int | None = Query(default=None),
    persona: Literal["analyst", "product_manager", "executive"] | None = Query(default=None),
) -> CursorPage[BriefingResponse]:
    """Cursor-paginated briefings, ``(created_at DESC, id DESC)`` (§7.1.1)."""
    page = clamp_limit(limit)
    stmt = select(Briefing).order_by(Briefing.created_at.desc(), Briefing.id.desc()).limit(page + 1)
    if persona is not None:
        stmt = stmt.where(Briefing.persona == persona)
    if cursor is not None:
        lt, li = decode_keyset(cursor)
        stmt = stmt.where(
            (Briefing.created_at < lt) | ((Briefing.created_at == lt) & (Briefing.id < li))
        )
    rows = list((await session.execute(stmt)).scalars().all())
    has_more = len(rows) > page
    rows = rows[:page]
    next_cursor = (
        encode_cursor([rows[-1].created_at.isoformat(), str(rows[-1].id)])
        if has_more and rows
        else None
    )
    return CursorPage[BriefingResponse](
        items=[_to_response(r) for r in rows], next_cursor=next_cursor, has_more=has_more
    )


@router.get("/latest", response_model=BriefingResponse, summary="The latest briefing for a persona")
async def latest_briefing(
    session: DbSession,
    user: CurrentUser,
    persona: Literal["analyst", "product_manager", "executive"] | None = Query(default=None),
) -> BriefingResponse:
    """The most recent briefing for ``persona`` (defaults to the caller's role variant)."""
    resolved = persona or _ROLE_TO_PERSONA.get(getattr(user, "role", "analyst"), "analyst")
    briefing = (
        await session.execute(
            select(Briefing)
            .where(Briefing.persona == resolved)
            .order_by(Briefing.briefing_date.desc(), Briefing.created_at.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    if briefing is None:
        raise ApiError(BRIEFING_NOT_FOUND, f"No briefing for persona '{resolved}'.", status=404)
    return _to_response(briefing)
