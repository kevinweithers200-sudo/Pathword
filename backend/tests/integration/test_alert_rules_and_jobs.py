"""Integration tests for alert-rule CRUD (§7.7.2) + the admin job trigger (§7.8.3).

Drives the ``alert_rules`` and ``admin`` router handlers directly against the
transactional ``db_session``. Verifies create/list/update/delete with ownership
RBAC (owner-or-admin), the duplicate-name 409, the "empty array = any" condition
mapping, and the admin on-demand job enqueue (+ audit-log row, + unknown-job 404).
The framework-level ``require_roles('admin')`` 403 is covered by the HTTP-layer
admin tests; here the handlers are called directly with an explicit admin user.

The duplicate-name 409 is its own test: it triggers an ``IntegrityError`` +
``session.rollback()``, and reusing that savepoint-joined session for further ops
in the same test poisons it (a fixture artifact — in production each request owns
its own session), so it must not share a session with later assertions.
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.routers.admin import trigger_job
from app.api.v1.routers.alert_rules import (
    create_alert_rule,
    delete_alert_rule,
    list_alert_rules,
    update_alert_rule,
)
from app.core.errors import ApiError
from app.models.audit_log import AuditLog
from app.models.user import User
from app.schemas.alert_rules import AlertRuleCreate, AlertRuleUpdate

pytestmark = pytest.mark.integration


async def _user(session: AsyncSession, role: str = "analyst") -> User:
    u = User(
        email=f"rule-{uuid.uuid4()}@pathword.test",
        password_hash="x",
        full_name="Rule User",
        role=role,
        is_active=True,
    )
    session.add(u)
    await session.flush()
    return u


class _FakeArqPool:
    """Minimal ARQ pool stand-in: records the enqueued function name."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def enqueue_job(self, function: str, *args: Any, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(function)
        return SimpleNamespace(job_id="01TESTJOBULID")


async def test_alert_rule_create_list_update_delete(db_session: AsyncSession) -> None:
    session = db_session
    owner = await _user(session)
    other = await _user(session)
    admin = await _user(session, role="admin")
    comp_id = uuid.uuid4()

    created = await create_alert_rule(
        AlertRuleCreate(
            name="Charter watch",
            event_types=["charter_approval", "regulatory_action"],
            competitor_ids=[comp_id],
            topic_ids=[],
            min_severity="medium",
            enabled=True,
        ),
        session,
        owner,
    )
    assert created.user_id == owner.id
    assert set(created.event_types) == {"charter_approval", "regulatory_action"}
    assert created.competitor_ids == [comp_id]
    assert created.topic_ids == []  # empty dimension → omitted in condition → []
    assert created.min_severity == "medium"
    assert created.enabled is True

    # Owner sees the rule; a different non-admin does not; admin sees all.
    assert created.id in {r.id for r in (await list_alert_rules(session, owner)).items}
    assert created.id not in {r.id for r in (await list_alert_rules(session, other)).items}
    assert created.id in {r.id for r in (await list_alert_rules(session, admin)).items}

    # A non-owner, non-admin cannot update → 403.
    with pytest.raises(ApiError) as forbidden:
        await update_alert_rule(created.id, AlertRuleUpdate(enabled=False), session, other)
    assert forbidden.value.status == 403

    # Owner updates: toggle enabled, raise severity, clear the event_types dimension.
    updated = await update_alert_rule(
        created.id,
        AlertRuleUpdate(enabled=False, min_severity="high", event_types=[]),
        session,
        owner,
    )
    assert updated.enabled is False
    assert updated.min_severity == "high"
    assert updated.event_types == []
    assert updated.competitor_ids == [comp_id]  # untouched dimension survives

    # Admin may delete another user's rule.
    resp = await delete_alert_rule(created.id, session, admin)
    assert resp.status_code == 204
    assert created.id not in {r.id for r in (await list_alert_rules(session, owner)).items}
    with pytest.raises(ApiError) as gone:
        await update_alert_rule(created.id, AlertRuleUpdate(name="x"), session, owner)
    assert gone.value.status == 404


async def test_alert_rule_duplicate_name_conflict(db_session: AsyncSession) -> None:
    session = db_session
    owner = await _user(session)
    await create_alert_rule(AlertRuleCreate(name="Charter watch"), session, owner)

    with pytest.raises(ApiError) as dup:
        await create_alert_rule(AlertRuleCreate(name="Charter watch"), session, owner)
    assert dup.value.status == 409
    assert dup.value.code == "DUPLICATE_RESOURCE"


async def test_admin_job_trigger(db_session: AsyncSession) -> None:
    session = db_session
    admin = await _user(session, role="admin")
    pool = _FakeArqPool()

    accepted = await trigger_job("run_trend_detection", session, pool, admin)
    assert accepted.job_name == "run_trend_detection"
    assert accepted.job_id.startswith("arq:")
    assert pool.calls == ["detect_trends"]  # friendly name → ARQ cron function

    # An audit_log row records the trigger.
    logged = (
        (await session.execute(select(AuditLog).where(AuditLog.action == "admin.job.triggered")))
        .scalars()
        .all()
    )
    assert any(row.detail.get("job_name") == "run_trend_detection" for row in logged)

    # Unknown job name → 404 JOB_NOT_FOUND.
    with pytest.raises(ApiError) as unknown:
        await trigger_job("nope", session, pool, admin)
    assert unknown.value.status == 404
    assert unknown.value.code == "JOB_NOT_FOUND"
