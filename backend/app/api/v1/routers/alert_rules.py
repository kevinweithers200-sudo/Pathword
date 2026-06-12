"""``/api/v1/alert-rules`` — alert-rule CRUD (§7.7.2 / §4.6 / FR-24).

RBAC (§7.2.2): every authenticated role may create, list, update, and delete its
**own** rules; ``admin`` may manage **any** rule. List returns the caller's own
rules (admin: all). The request's ``eventTypes`` / ``competitorIds`` / ``topicIds``
/ ``minConfidence`` collapse into the ``alert_rules.condition`` jsonb the
``alert_agent`` evaluates, with empty dimensions omitted so "empty = any" holds.
"""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Response, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.api.deps import CurrentUser, DbSession
from app.core.errors import DUPLICATE_RESOURCE, FORBIDDEN, ApiError
from app.core.pagination import CursorPage, clamp_limit, decode_keyset, encode_cursor
from app.models.alert_rule import AlertRule
from app.models.user import User
from app.schemas.alert_rules import AlertRuleCreate, AlertRuleResponse, AlertRuleUpdate
from app.services.audit_service import record_audit

router = APIRouter()

# §7.1.2 registry code (defined locally like ALERT_NOT_FOUND / BRIEFING_NOT_FOUND).
RULE_NOT_FOUND = "RULE_NOT_FOUND"


def _rule_snapshot(rule: AlertRule) -> dict[str, Any]:
    """A JSON-serializable snapshot of a rule's definition for the audit ``detail``.

    §13.4 records the full before/after rule definition on create/update/delete; the
    ``condition`` jsonb already stores stringified ids, so the snapshot is directly
    JSON-serializable.
    """
    return {
        "name": rule.name,
        "description": rule.description,
        "condition": dict(rule.condition or {}),
        "min_severity": rule.min_severity,
        "is_enabled": rule.is_enabled,
    }


def _to_response(r: AlertRule) -> AlertRuleResponse:
    cond = r.condition or {}
    return AlertRuleResponse(
        id=r.id,
        user_id=r.created_by,
        name=r.name,
        description=r.description,
        event_types=list(cond.get("event_types", [])),
        competitor_ids=[uuid.UUID(c) for c in cond.get("competitor_ids", [])],
        topic_ids=[uuid.UUID(t) for t in cond.get("topic_ids", [])],
        min_confidence=cond.get("min_confidence"),
        min_severity=r.min_severity,
        enabled=r.is_enabled,
        created_at=r.created_at,
        updated_at=r.updated_at,
    )


def _set_dimension(condition: dict[str, Any], key: str, values: list[Any] | None) -> None:
    """Set ``condition[key]`` to a non-empty stringified list, else omit it (→ "any")."""
    if values:
        condition[key] = [str(v) for v in values]
    else:
        condition.pop(key, None)


async def _load_owned(session: DbSession, rule_id: uuid.UUID, user: User) -> AlertRule:
    """Load a rule, enforcing owner-or-admin access (404 unknown, 403 not owner)."""
    rule = (
        await session.execute(select(AlertRule).where(AlertRule.id == rule_id))
    ).scalar_one_or_none()
    if rule is None:
        raise ApiError(RULE_NOT_FOUND, "Alert rule not found.", status=404)
    if rule.created_by != user.id and user.role != "admin":
        raise ApiError(FORBIDDEN, "You do not have permission to manage this rule.", status=403)
    return rule


@router.get("", response_model=CursorPage[AlertRuleResponse], summary="List alert rules")
async def list_alert_rules(
    session: DbSession,
    user: CurrentUser,
    cursor: str | None = None,
    limit: int | None = None,
) -> CursorPage[AlertRuleResponse]:
    """Cursor-paginated rules, ``(created_at DESC, id DESC)``; own rules (admin: all)."""
    page = clamp_limit(limit)
    stmt = (
        select(AlertRule).order_by(AlertRule.created_at.desc(), AlertRule.id.desc()).limit(page + 1)
    )
    if user.role != "admin":
        stmt = stmt.where(AlertRule.created_by == user.id)
    if cursor is not None:
        lt, li = decode_keyset(cursor)
        stmt = stmt.where(
            (AlertRule.created_at < lt) | ((AlertRule.created_at == lt) & (AlertRule.id < li))
        )
    rows = list((await session.execute(stmt)).scalars().all())
    has_more = len(rows) > page
    rows = rows[:page]
    next_cursor = (
        encode_cursor([rows[-1].created_at.isoformat(), str(rows[-1].id)])
        if has_more and rows
        else None
    )
    return CursorPage[AlertRuleResponse](
        items=[_to_response(r) for r in rows], next_cursor=next_cursor, has_more=has_more
    )


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    response_model=AlertRuleResponse,
    summary="Create an alert rule",
)
async def create_alert_rule(
    body: AlertRuleCreate,
    session: DbSession,
    user: CurrentUser,
) -> AlertRuleResponse:
    """Create a rule owned by the caller (§7.7.2). Duplicate name → 409."""
    condition: dict[str, Any] = {}
    _set_dimension(condition, "event_types", body.event_types)
    _set_dimension(condition, "competitor_ids", body.competitor_ids)
    _set_dimension(condition, "topic_ids", body.topic_ids)
    if body.min_confidence is not None:
        condition["min_confidence"] = body.min_confidence

    rule = AlertRule(
        created_by=user.id,
        name=body.name,
        description=body.description,
        condition=condition,
        min_severity=body.min_severity,
        is_enabled=body.enabled,
    )
    session.add(rule)
    try:
        await session.flush()
    except IntegrityError as exc:
        await session.rollback()
        raise ApiError(
            DUPLICATE_RESOURCE,
            "You already have an alert rule with this name.",
            status=409,
            details={"name": body.name},
        ) from exc
    record_audit(
        session,
        action="alert_rule.create",
        resource_type="alert_rule",
        user_id=user.id,
        resource_id=rule.id,
        detail={"after": _rule_snapshot(rule)},
    )
    await session.commit()
    return _to_response(rule)


@router.patch("/{rule_id}", response_model=AlertRuleResponse, summary="Update an alert rule")
async def update_alert_rule(
    rule_id: uuid.UUID,
    body: AlertRuleUpdate,
    session: DbSession,
    user: CurrentUser,
) -> AlertRuleResponse:
    """Partial update (owner or admin). Only provided fields change (§7.7.2)."""
    rule = await _load_owned(session, rule_id, user)
    before = _rule_snapshot(rule)
    data = body.model_dump(exclude_unset=True)

    if "name" in data:
        rule.name = data["name"]
    if "description" in data and data["description"] is not None:
        rule.description = data["description"]
    if "min_severity" in data and data["min_severity"] is not None:
        rule.min_severity = data["min_severity"]
    if "enabled" in data and data["enabled"] is not None:
        rule.is_enabled = data["enabled"]

    condition = dict(rule.condition or {})
    if "event_types" in data:
        _set_dimension(condition, "event_types", data["event_types"])
    if "competitor_ids" in data:
        _set_dimension(condition, "competitor_ids", body.competitor_ids)
    if "topic_ids" in data:
        _set_dimension(condition, "topic_ids", body.topic_ids)
    if "min_confidence" in data:
        if data["min_confidence"] is None:
            condition.pop("min_confidence", None)
        else:
            condition["min_confidence"] = data["min_confidence"]
    rule.condition = condition

    try:
        await session.flush()
    except IntegrityError as exc:
        await session.rollback()
        raise ApiError(
            DUPLICATE_RESOURCE,
            "You already have an alert rule with this name.",
            status=409,
            details={"name": rule.name},
        ) from exc
    record_audit(
        session,
        action="alert_rule.update",
        resource_type="alert_rule",
        user_id=user.id,
        resource_id=rule.id,
        detail={"before": before, "after": _rule_snapshot(rule)},
    )
    await session.commit()
    return _to_response(rule)


@router.delete("/{rule_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Delete an alert rule")
async def delete_alert_rule(
    rule_id: uuid.UUID,
    session: DbSession,
    user: CurrentUser,
) -> Response:
    """Delete a rule (owner or admin). Existing alerts survive (FK SET NULL)."""
    rule = await _load_owned(session, rule_id, user)
    before = _rule_snapshot(rule)
    record_audit(
        session,
        action="alert_rule.delete",
        resource_type="alert_rule",
        user_id=user.id,
        resource_id=rule.id,
        detail={"before": before},
    )
    await session.delete(rule)
    await session.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
