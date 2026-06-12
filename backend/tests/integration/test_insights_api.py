"""Integration tests for ``POST /api/v1/insights`` on-demand assessment (§7.6.5).

Drives the real FastAPI app over ASGI with the per-test savepoint-isolated
``db_session`` and a STUBBED ARQ pool (captures ``enqueue_job`` + emulates the
Redis SET-NX/GET/DELETE in-flight guard) — no Redis, no worker, no LLM spend.
Covers the eventId happy path (202 + enqueue + audit), the request-validation
gates (both/neither, the reconciled trendId gap, unknown event), the per-target
409 in-flight guard, and that any authenticated role may request one.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from decimal import Decimal

import httpx
import pytest
import pytest_asyncio
from httpx import ASGITransport
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_arq_pool
from app.core.db import get_db_session
from app.core.security import create_access_token, hash_password
from app.main import create_app
from app.models.audit_log import AuditLog
from app.models.document import Document
from app.models.event import Event
from app.models.source import Source
from app.models.topic import Topic
from app.models.trend import Trend
from app.models.user import User

pytestmark = pytest.mark.integration


class _FakeJob:
    def __init__(self, job_id: str) -> None:
        self.job_id = job_id


class _StubArqPool:
    """Captures enqueue_job + emulates the SET-NX/GET/DELETE in-flight guard (no Redis)."""

    def __init__(self) -> None:
        self.enqueued: list[tuple[str, tuple[object, ...], dict[str, object]]] = []
        self._kv: dict[str, object] = {}
        self._counter = 0

    async def set(
        self, name: str, value: object, nx: bool = False, ex: int | None = None
    ) -> bool | None:
        if nx and name in self._kv:
            return None
        self._kv[name] = value
        return True

    async def get(self, name: str) -> object:
        return self._kv.get(name)

    async def delete(self, *names: str) -> int:
        removed = 0
        for name in names:
            removed += int(self._kv.pop(name, None) is not None)
        return removed

    async def enqueue_job(self, function: str, *args: object, **kwargs: object) -> _FakeJob:
        self._counter += 1
        self.enqueued.append((function, args, kwargs))
        return _FakeJob(f"job{self._counter}")

    def assess_calls(self) -> list[tuple[object, ...]]:
        return [args for fn, args, _ in self.enqueued if fn == "assess_event_impact"]

    def trend_calls(self) -> list[tuple[object, ...]]:
        return [args for fn, args, _ in self.enqueued if fn == "assess_trend_impact"]


@pytest.fixture(name="arq_stub")
def _arq_stub() -> _StubArqPool:
    return _StubArqPool()


@pytest_asyncio.fixture(name="client", loop_scope="session")
async def _client(
    db_session: AsyncSession, arq_stub: _StubArqPool
) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app()

    async def _override_db() -> AsyncIterator[AsyncSession]:
        yield db_session

    async def _override_arq() -> _StubArqPool:
        return arq_stub

    app.dependency_overrides[get_db_session] = _override_db
    app.dependency_overrides[get_arq_pool] = _override_arq
    try:
        async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            yield c
    finally:
        app.dependency_overrides.clear()


async def _seed_user(db_session: AsyncSession, *, role: str = "analyst") -> User:
    user = User(
        email=f"{role}-{uuid.uuid4()}@pathword.local",
        password_hash=hash_password("Pathword!Demo1"),
        full_name=role.title(),
        role=role,
        is_active=True,
    )
    db_session.add(user)
    await db_session.flush()
    return user


async def _seed_event(db_session: AsyncSession) -> Event:
    source = Source(name=f"src-{uuid.uuid4()}", source_type="mock", source_key="mock")
    db_session.add(source)
    await db_session.flush()
    doc = Document(
        source_id=source.id,
        doc_type="press_release",
        title="Insight fixture doc",
        published_at=datetime(2026, 6, 9, tzinfo=UTC),
        raw_text="body",
        content_hash=f"{uuid.uuid4().hex}{uuid.uuid4().hex}"[:64],
        language="en",
        status="processed",
        is_synthetic=True,
    )
    db_session.add(doc)
    await db_session.flush()
    event = Event(
        document_id=doc.id,
        event_type="product_launch",
        title="Insight fixture event",
        summary="A fixture event to assess.",
        confidence=Decimal("0.900"),
    )
    db_session.add(event)
    await db_session.flush()
    return event


def _auth(token: object) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def test_request_for_event_returns_202_enqueues_and_audits(
    client: httpx.AsyncClient, db_session: AsyncSession, arq_stub: _StubArqPool
) -> None:
    """POST {eventId, focus} → 202; one assess_event_impact(event_id) enqueued; an
    insight.request audit row (carrying focus + job_id) is written (§7.6.5, FR-35)."""
    user = await _seed_user(db_session)
    event = await _seed_event(db_session)

    resp = await client.post(
        "/api/v1/insights",
        json={"eventId": str(event.id), "focus": "embedded lending exposure"},
        headers=_auth(create_access_token(user)),
    )
    assert resp.status_code == 202, resp.text
    body = resp.json()
    assert body["jobId"].startswith("arq:")
    assert body["status"] == "queued"
    assert body["eventId"] == str(event.id)

    calls = arq_stub.assess_calls()
    assert len(calls) == 1
    # The focus steer is threaded through to the enqueued assess_event_impact job (§7.6.5).
    assert calls[0] == (str(event.id), "embedded lending exposure")

    audit = await db_session.scalar(select(AuditLog).where(AuditLog.action == "insight.request"))
    assert audit is not None
    assert audit.resource_type == "event"
    assert str(audit.resource_id) == str(event.id)
    assert audit.user_id == user.id
    assert audit.detail["focus"] == "embedded lending exposure"
    assert audit.detail["job_id"] == body["jobId"]


async def test_any_role_may_request(client: httpx.AsyncClient, db_session: AsyncSession) -> None:
    """An executive (a read-heavy role) may also request an assessment (all roles X)."""
    exec_user = await _seed_user(db_session, role="executive")
    event = await _seed_event(db_session)
    resp = await client.post(
        "/api/v1/insights",
        json={"eventId": str(event.id)},
        headers=_auth(create_access_token(exec_user)),
    )
    assert resp.status_code == 202, resp.text


async def test_both_or_neither_target_is_400(
    client: httpx.AsyncClient, db_session: AsyncSession
) -> None:
    """Neither or both of eventId/trendId → 400 VALIDATION_ERROR."""
    user = await _seed_user(db_session)
    token = create_access_token(user)

    neither = await client.post("/api/v1/insights", json={}, headers=_auth(token))
    assert neither.status_code == 400, neither.text
    assert neither.json()["error"]["code"] == "VALIDATION_ERROR"

    both = await client.post(
        "/api/v1/insights",
        json={"eventId": str(uuid.uuid4()), "trendId": str(uuid.uuid4())},
        headers=_auth(token),
    )
    assert both.status_code == 400, both.text
    assert both.json()["error"]["code"] == "VALIDATION_ERROR"


async def _seed_trend(db_session: AsyncSession) -> Trend:
    from datetime import date
    from decimal import Decimal

    topic = await db_session.scalar(select(Topic).limit(1))
    assert topic is not None  # migration-seeded reference data
    trend = Trend(
        topic_id=topic.id,
        title="Surge in custody + stablecoin launches",
        z_score=Decimal("2.5"),
        window_start=date(2026, 6, 5),
        window_end=date(2026, 6, 12),
    )
    db_session.add(trend)
    await db_session.flush()
    return trend


async def test_request_for_trend_returns_202_and_enqueues(
    client: httpx.AsyncClient, db_session: AsyncSession, arq_stub: _StubArqPool
) -> None:
    """POST {trendId} → 202; one assess_trend_impact(trend_id) enqueued (§7.6.5)."""
    user = await _seed_user(db_session)
    trend = await _seed_trend(db_session)
    resp = await client.post(
        "/api/v1/insights",
        json={"trendId": str(trend.id), "focus": "our roadmap exposure"},
        headers=_auth(create_access_token(user)),
    )
    assert resp.status_code == 202, resp.text
    body = resp.json()
    assert body["trendId"] == str(trend.id)
    assert body["eventId"] is None
    calls = arq_stub.trend_calls()
    assert len(calls) == 1
    assert calls[0] == (str(trend.id), "our roadmap exposure")

    audit = await db_session.scalar(select(AuditLog).where(AuditLog.action == "insight.request"))
    assert audit is not None
    assert audit.resource_type == "trend"
    assert str(audit.resource_id) == str(trend.id)


async def test_unknown_trend_is_404(client: httpx.AsyncClient, db_session: AsyncSession) -> None:
    """An unknown trendId → 404 TREND_NOT_FOUND."""
    user = await _seed_user(db_session)
    missing = uuid.uuid4()
    resp = await client.post(
        "/api/v1/insights",
        json={"trendId": str(missing)},
        headers=_auth(create_access_token(user)),
    )
    assert resp.status_code == 404, resp.text
    err = resp.json()["error"]
    assert err["code"] == "TREND_NOT_FOUND"
    assert err["details"]["trendId"] == str(missing)


async def test_unknown_event_is_404(client: httpx.AsyncClient, db_session: AsyncSession) -> None:
    """An unknown eventId → 404 EVENT_NOT_FOUND."""
    user = await _seed_user(db_session)
    missing = uuid.uuid4()
    resp = await client.post(
        "/api/v1/insights",
        json={"eventId": str(missing)},
        headers=_auth(create_access_token(user)),
    )
    assert resp.status_code == 404, resp.text
    err = resp.json()["error"]
    assert err["code"] == "EVENT_NOT_FOUND"
    assert err["details"]["eventId"] == str(missing)


async def test_second_request_while_in_flight_conflicts(
    client: httpx.AsyncClient, db_session: AsyncSession, arq_stub: _StubArqPool
) -> None:
    """A second request for the same event while one is in flight → 409 with
    details.activeJobId equal to the first job's id (per-target Redis key)."""
    user = await _seed_user(db_session)
    event = await _seed_event(db_session)
    token = create_access_token(user)

    first = await client.post(
        "/api/v1/insights", json={"eventId": str(event.id)}, headers=_auth(token)
    )
    assert first.status_code == 202, first.text
    first_job_id = first.json()["jobId"]

    second = await client.post(
        "/api/v1/insights", json={"eventId": str(event.id)}, headers=_auth(token)
    )
    assert second.status_code == 409, second.text
    err = second.json()["error"]
    assert err["code"] == "DUPLICATE_RESOURCE"
    assert err["details"]["activeJobId"] == first_job_id

    assert len(arq_stub.assess_calls()) == 1
