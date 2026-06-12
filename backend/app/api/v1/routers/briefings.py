"""``/api/v1/briefings`` — list + latest-per-persona + on-demand regenerate (§7.6/§7.7.4/§4.3)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Literal

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy import select

from app.api.deps import ArqPool, CurrentUser, DbSession, require_roles
from app.core.errors import DUPLICATE_RESOURCE, ENQUEUE_FAILED, ApiError
from app.core.pagination import CursorPage, clamp_limit, decode_keyset, encode_cursor
from app.models.briefing import Briefing
from app.models.user import User
from app.schemas.common import ApiModel
from app.schemas.reads import BriefingResponse
from app.services.audit_service import record_audit

router = APIRouter()

BRIEFING_NOT_FOUND = "BRIEFING_NOT_FOUND"

# §7.7.4: regeneration always produces all three persona variants in one run.
_BRIEFING_PERSONAS = ["analyst", "product_manager", "executive"]

# §7.7.4 in-flight guard: a Redis key claimed for the day (TTL 15 min) serializes
# concurrent regenerations; the TTL is also the release (no explicit clear needed).
_BRIEFING_INFLIGHT_TTL_SECONDS = 900

# admin OR analyst may regenerate (§13.2.1 / FR-23); pm + exec are read-only → 403.
RequireBriefingRegenerator = Depends(require_roles("admin", "analyst"))


class BriefingRegenerateAccepted(ApiModel):
    """``POST /api/v1/briefings`` 202 body (§7.7.4)."""

    job_id: str
    status: str = "queued"
    briefing_date: date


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


def _decode_redis_value(raw: object) -> str | None:
    """Normalise a Redis GET result (bytes | str | None) to a plain string."""
    if raw is None:
        return None
    return raw.decode() if isinstance(raw, bytes) else str(raw)


@router.post(
    "",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=BriefingRegenerateAccepted,
    summary="Regenerate today's briefing on demand (admin/analyst)",
)
async def regenerate_briefing(
    session: DbSession,
    arq_pool: ArqPool,
    user: User = RequireBriefingRegenerator,
) -> BriefingRegenerateAccepted:
    """Regenerate the current-day briefing (all three persona variants) on demand (§7.7.4).

    ``admin`` or ``analyst`` only (``product_manager`` / ``executive`` get 403 via the
    role dependency). The request body is empty: regeneration always covers today and
    enqueues the existing ``compose_daily_briefing`` ARQ job (the same job the 06:00 UTC
    cron runs), whose new ``briefings`` rows supersede the morning run. A regeneration
    while one is already in flight returns ``409 DUPLICATE_RESOURCE`` with
    ``details.activeJobId`` — serialized by a per-day Redis key
    (``briefing:inflight:<date>``, TTL 15 min, which is also the release). A queue
    outage releases the claim and surfaces ``503 ENQUEUE_FAILED``. Writes the
    ``briefing.generate`` audit row (§13.4) in the same transaction.
    """
    today = datetime.now(UTC).date()
    inflight_key = f"briefing:inflight:{today.isoformat()}"

    # Claim the day atomically (SET NX). A failed claim means a regeneration is already
    # in flight → surface its job id (the key's value) as 409 details.activeJobId.
    claimed = await arq_pool.set(
        inflight_key, "pending", nx=True, ex=_BRIEFING_INFLIGHT_TTL_SECONDS
    )
    if not claimed:
        active_job_id = _decode_redis_value(await arq_pool.get(inflight_key))
        raise ApiError(
            DUPLICATE_RESOURCE,
            "A briefing regeneration is already in progress for today.",
            status=409,
            details={"activeJobId": active_job_id},
        )

    # Enqueue the briefing job. On failure, release the claim so the next POST can retry
    # cleanly (the TTL would also free it, but releasing now avoids a 15-min dead window).
    try:
        job = await arq_pool.enqueue_job("compose_daily_briefing")
    except Exception as exc:
        await arq_pool.delete(inflight_key)
        raise ApiError(
            ENQUEUE_FAILED,
            "Could not enqueue the briefing job; please retry.",
            status=503,
        ) from exc
    if job is None:
        await arq_pool.delete(inflight_key)
        raise ApiError(
            ENQUEUE_FAILED, "Could not enqueue the briefing job; please retry.", status=503
        )

    job_id = f"arq:{job.job_id}"
    # Record the real job id under the day's key (refresh the TTL) so a concurrent 409
    # reports a meaningful activeJobId instead of the "pending" placeholder.
    await arq_pool.set(inflight_key, job_id, ex=_BRIEFING_INFLIGHT_TTL_SECONDS)

    # §13.4: audit the manual regeneration. The job's trace_id is generated inside the
    # worker run (not available at enqueue), so the arq job_id is the correlation handle.
    record_audit(
        session,
        action="briefing.generate",
        resource_type="briefing",
        user_id=user.id,
        detail={"persona_set": _BRIEFING_PERSONAS, "trigger_source": "manual", "job_id": job_id},
    )
    await session.commit()

    return BriefingRegenerateAccepted(job_id=job_id, briefing_date=today)
