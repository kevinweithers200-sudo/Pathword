"""``/api/v1/alerts`` — list alerts + PATCH acknowledge/resolve (§7.6 / §4.6)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Literal

from fastapi import APIRouter, Query
from sqlalchemy import func, select

from app.api.deps import CurrentUser, DbSession
from app.core.errors import ApiError
from app.core.pagination import CursorPage, clamp_limit, decode_keyset, encode_cursor
from app.models.alert import Alert
from app.schemas.common import ApiModel
from app.schemas.reads import AlertResponse
from app.services.audit_service import record_audit

# §13.4 catalog: PATCH /alerts/{id} maps the target status to its audited action.
_STATUS_TO_AUDIT_ACTION = {"acknowledged": "alert.acknowledge", "resolved": "alert.resolve"}

router = APIRouter()

ALERT_NOT_FOUND = "ALERT_NOT_FOUND"


class AcknowledgeAlertRequest(ApiModel):
    """PATCH body: move an alert to ``acknowledged`` or ``resolved`` (or reopen)."""

    status: Literal["open", "acknowledged", "resolved"]


def _to_response(a: Alert) -> AlertResponse:
    return AlertResponse(
        id=a.id,
        alert_rule_id=a.alert_rule_id,
        event_id=a.event_id,
        trend_id=a.trend_id,
        title=a.title,
        body=a.body,
        severity=a.severity,
        status=a.status,
        acknowledged_at=a.acknowledged_at,
        created_at=a.created_at,
    )


@router.get("", response_model=CursorPage[AlertResponse], summary="List alerts, newest first")
async def list_alerts(
    session: DbSession,
    _user: CurrentUser,
    cursor: str | None = Query(default=None),
    limit: int | None = Query(default=None),
    severity: str | None = Query(default=None, description="Filter by severity."),
    status: str | None = Query(default=None, description="Filter by status."),
) -> CursorPage[AlertResponse]:
    """Cursor-paginated alerts, ``(created_at DESC, id DESC)`` (§7.1.1)."""
    page = clamp_limit(limit)
    stmt = select(Alert).order_by(Alert.created_at.desc(), Alert.id.desc()).limit(page + 1)
    if severity is not None:
        stmt = stmt.where(Alert.severity == severity)
    if status is not None:
        stmt = stmt.where(Alert.status == status)
    if cursor is not None:
        lt, li = decode_keyset(cursor)
        stmt = stmt.where((Alert.created_at < lt) | ((Alert.created_at == lt) & (Alert.id < li)))
    rows = list((await session.execute(stmt)).scalars().all())
    has_more = len(rows) > page
    rows = rows[:page]
    next_cursor = (
        encode_cursor([rows[-1].created_at.isoformat(), str(rows[-1].id)])
        if has_more and rows
        else None
    )
    return CursorPage[AlertResponse](
        items=[_to_response(r) for r in rows], next_cursor=next_cursor, has_more=has_more
    )


@router.patch("/{alert_id}", response_model=AlertResponse, summary="Acknowledge/resolve an alert")
async def update_alert(
    alert_id: uuid.UUID,
    body: AcknowledgeAlertRequest,
    session: DbSession,
    user: CurrentUser,
) -> AlertResponse:
    """Transition an alert's ``status``; stamps the acknowledging user/time (§7.6)."""
    alert = (await session.execute(select(Alert).where(Alert.id == alert_id))).scalar_one_or_none()
    if alert is None:
        raise ApiError(ALERT_NOT_FOUND, "Alert not found.", status=404)
    previous_status = alert.status
    alert.status = body.status
    now = datetime.now(UTC)
    if body.status in ("acknowledged", "resolved"):
        alert.acknowledged_by = user.id
        alert.acknowledged_at = alert.acknowledged_at or now
        if body.status == "resolved":
            alert.resolved_at = now
    # §13.4: audit the ack/resolve transition in the same transaction (the action
    # itself). A no-op reopen ("open") is not in the catalog, so it is not audited.
    audit_action = _STATUS_TO_AUDIT_ACTION.get(body.status)
    if audit_action is not None:
        record_audit(
            session,
            action=audit_action,
            resource_type="alert",
            user_id=user.id,
            resource_id=alert.id,
            detail={"previous_status": previous_status, "new_status": body.status},
        )
    await session.flush()
    await session.commit()
    return _to_response(alert)


@router.get("/unread-count", summary="Count of open (unread) alerts")
async def unread_count(session: DbSession, _user: CurrentUser) -> dict[str, int]:
    """The nav badge count: alerts still in ``open`` status (§8 / §7.6)."""
    count = (
        await session.execute(select(func.count()).select_from(Alert).where(Alert.status == "open"))
    ).scalar_one()
    return {"count": int(count)}
