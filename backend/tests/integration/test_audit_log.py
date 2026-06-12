"""Integration tests for audit logging + ``GET /admin/audit-log`` (§13.4, §7.8.5).

Drives the real FastAPI app over ASGI (the conftest ``app_client`` fixture, whose
handlers share the per-test savepoint-isolated ``db_session`` so rows the handler
commits are visible to the test body and all roll back afterwards). Asserts the
§13.4 catalog actions are written in the SAME transaction as the action they record,
and that the admin read endpoint is admin-only, filterable, and cursor-paginated.

The ``pathword_test`` DB is migration-seeded with reference data only and no
``audit_log`` rows, so every audited row a test sees is one it created.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from datetime import date
from decimal import Decimal

import httpx
import pytest
import pytest_asyncio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import create_access_token, hash_password
from app.models.alert import Alert
from app.models.topic import Topic
from app.models.trend import Trend
from app.models.user import User

pytestmark = pytest.mark.integration

_PASSWORD = "Pathword!Demo1"


@pytest_asyncio.fixture(name="users", loop_scope="session")
async def _users(db_session: AsyncSession) -> AsyncIterator[dict[str, object]]:
    """Seed an admin + analyst user (known password) and mint their bearer tokens."""
    admin = User(
        email=f"admin-{uuid.uuid4()}@pathword.local",
        password_hash=hash_password(_PASSWORD),
        full_name="Avery Admin",
        role="admin",
        is_active=True,
    )
    analyst = User(
        email=f"analyst-{uuid.uuid4()}@pathword.local",
        password_hash=hash_password(_PASSWORD),
        full_name="Dana Analyst",
        role="analyst",
        is_active=True,
    )
    db_session.add_all([admin, analyst])
    await db_session.flush()
    yield {
        "admin": admin,
        "analyst": analyst,
        "admin_token": create_access_token(admin),
        "analyst_token": create_access_token(analyst),
    }


def _auth(token: object) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def _make_open_alert(db_session: AsyncSession) -> Alert:
    """Create an ``open`` alert (via a minimal trend, to satisfy the check constraint)."""
    topic = await db_session.scalar(select(Topic).limit(1))
    assert topic is not None  # migration-seeded reference data
    trend = Trend(
        topic_id=topic.id,
        title="Audit fixture trend",
        z_score=Decimal("3.0"),
        window_start=date(2026, 6, 1),
        window_end=date(2026, 6, 8),
    )
    db_session.add(trend)
    await db_session.flush()
    alert = Alert(trend_id=trend.id, title="Audit fixture alert", body="b", severity="high")
    db_session.add(alert)
    await db_session.flush()
    return alert


# ---------------------------------------------------------------------------
# Mutating actions write the §13.4 catalog rows (in-transaction).
# ---------------------------------------------------------------------------


async def test_alert_acknowledge_writes_audit_row(
    app_client: httpx.AsyncClient, db_session: AsyncSession, users: dict[str, object]
) -> None:
    """PATCH alert→acknowledged writes ``alert.acknowledge`` (the Phase-6 verify)."""
    alert = await _make_open_alert(db_session)

    resp = await app_client.patch(
        f"/api/v1/alerts/{alert.id}",
        json={"status": "acknowledged"},
        headers=_auth(users["analyst_token"]),
    )
    assert resp.status_code == 200, resp.text

    log = await app_client.get("/api/v1/admin/audit-log", headers=_auth(users["admin_token"]))
    assert log.status_code == 200, log.text
    items = log.json()["items"]
    # The acknowledge row is the most recent (sorted created_at DESC, id DESC).
    top = items[0]
    assert top["action"] == "alert.acknowledge"
    assert top["resourceType"] == "alert"
    assert top["resourceId"] == str(alert.id)
    assert top["userId"] == str(users["analyst"].id)  # type: ignore[attr-defined]
    assert top["detail"] == {"previous_status": "open", "new_status": "acknowledged"}


async def test_alert_rule_create_writes_audit_row(
    app_client: httpx.AsyncClient, users: dict[str, object]
) -> None:
    """POST /alert-rules writes ``alert_rule.create`` with the new rule snapshot."""
    created = await app_client.post(
        "/api/v1/alert-rules",
        json={"name": "Audited rule", "minSeverity": "high"},
        headers=_auth(users["analyst_token"]),
    )
    assert created.status_code == 201, created.text
    rule_id = created.json()["id"]

    log = await app_client.get(
        "/api/v1/admin/audit-log",
        params={"action": "alert_rule.create"},
        headers=_auth(users["admin_token"]),
    )
    assert log.status_code == 200, log.text
    items = log.json()["items"]
    assert len(items) == 1
    row = items[0]
    assert row["resourceType"] == "alert_rule"
    assert row["resourceId"] == rule_id
    assert row["userId"] == str(users["analyst"].id)  # type: ignore[attr-defined]
    assert row["detail"]["after"]["name"] == "Audited rule"
    assert row["detail"]["after"]["min_severity"] == "high"


async def test_login_success_and_failure_are_audited(
    app_client: httpx.AsyncClient, users: dict[str, object]
) -> None:
    """A good and a bad login each write a ``user`` audit row; the failure carries
    the attempted email and NEVER the password (§13.4)."""
    email = users["analyst"].email  # type: ignore[attr-defined]

    ok = await app_client.post("/api/v1/auth/login", json={"email": email, "password": _PASSWORD})
    assert ok.status_code == 200, ok.text
    bad = await app_client.post("/api/v1/auth/login", json={"email": email, "password": "nope"})
    assert bad.status_code == 401, bad.text

    log = await app_client.get(
        "/api/v1/admin/audit-log",
        params={"resourceType": "user"},
        headers=_auth(users["admin_token"]),
    )
    assert log.status_code == 200, log.text
    actions = [item["action"] for item in log.json()["items"]]
    assert "auth.login.success" in actions
    assert "auth.login.failure" in actions

    failure = next(i for i in log.json()["items"] if i["action"] == "auth.login.failure")
    assert failure["detail"]["email"] == email
    assert "password" not in failure["detail"]
    assert failure["userId"] == str(users["analyst"].id)  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# GET /admin/audit-log — RBAC, filters, pagination.
# ---------------------------------------------------------------------------


async def test_audit_log_requires_admin(
    app_client: httpx.AsyncClient, users: dict[str, object]
) -> None:
    """A non-admin caller is forbidden from the audit trail (matrix §13.2.1)."""
    resp = await app_client.get("/api/v1/admin/audit-log", headers=_auth(users["analyst_token"]))
    assert resp.status_code == 403, resp.text
    assert resp.json()["error"]["code"] == "FORBIDDEN"

    anon = await app_client.get("/api/v1/admin/audit-log")
    assert anon.status_code == 401, anon.text


async def test_audit_log_filter_by_action(
    app_client: httpx.AsyncClient, db_session: AsyncSession, users: dict[str, object]
) -> None:
    """``action`` filters to the exact dotted name; other catalog rows are excluded."""
    alert = await _make_open_alert(db_session)
    await app_client.patch(
        f"/api/v1/alerts/{alert.id}",
        json={"status": "resolved"},
        headers=_auth(users["analyst_token"]),
    )
    await app_client.post(
        "/api/v1/alert-rules",
        json={"name": "Another rule"},
        headers=_auth(users["analyst_token"]),
    )

    resolved = await app_client.get(
        "/api/v1/admin/audit-log",
        params={"action": "alert.resolve"},
        headers=_auth(users["admin_token"]),
    )
    assert resolved.status_code == 200, resolved.text
    items = resolved.json()["items"]
    assert len(items) == 1
    assert items[0]["action"] == "alert.resolve"
    assert items[0]["resourceId"] == str(alert.id)


async def test_audit_log_cursor_pagination(
    app_client: httpx.AsyncClient, users: dict[str, object]
) -> None:
    """``limit`` + ``cursor`` page newest-first through the trail without overlap."""
    for i in range(3):
        created = await app_client.post(
            "/api/v1/alert-rules",
            json={"name": f"Paging rule {i}"},
            headers=_auth(users["analyst_token"]),
        )
        assert created.status_code == 201, created.text

    first = await app_client.get(
        "/api/v1/admin/audit-log",
        params={"action": "alert_rule.create", "limit": 1},
        headers=_auth(users["admin_token"]),
    )
    assert first.status_code == 200, first.text
    body = first.json()
    assert len(body["items"]) == 1
    assert body["hasMore"] is True
    assert body["nextCursor"] is not None

    second = await app_client.get(
        "/api/v1/admin/audit-log",
        params={"action": "alert_rule.create", "limit": 1, "cursor": body["nextCursor"]},
        headers=_auth(users["admin_token"]),
    )
    assert second.status_code == 200, second.text
    # Distinct rows across pages (no overlap).
    assert second.json()["items"][0]["id"] != body["items"][0]["id"]
