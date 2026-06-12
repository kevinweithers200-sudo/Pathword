"""Integration tests for the chat API + SSE streaming (§7.5, P3.7).

Exercises the four ``/api/v1/chat`` endpoints end-to-end against the tiny seeded
corpus in ``pathword_test`` (the same FTS-anchored corpus the research_agent tests
use) with a :class:`~tests.fakes.fake_provider.FakeLLMProvider` driving every LLM
node — no OpenAI spend. Retrieval is real Postgres hybrid SQL.

The app is built via :func:`create_app` with three dependency overrides:
- ``get_db_session`` → the per-test transactional ``db_session`` (savepoint-isolated).
- ``get_provider`` → a per-test :class:`FakeLLMProvider` whose recorder writes
  ``llm_calls`` rows into the SAME ``db_session`` (so the ``usage`` event, sourced from
  the final ``generate_with_citations`` row, has a row to read).
- ``get_checkpointer`` → a ``MemorySaver`` (the Postgres saver's behavior, offline).

Coverage (the P3.7 task matrix):
1. Create + list + ownership (a second user gets 404 SESSION_NOT_FOUND on both GET
   and POST /messages — the POST 404 is a plain JSON error, NOT a 200 stream).
2. SSE happy path: node → token → citation → usage → done, ``id:`` strictly
   increasing, the user message persisted before/independent of the assistant row.
3. Read-back: GET /{id} returns the turn's messages with resolved citations that
   match the streamed citations.
4. Restart path: a bogus-citation regen yields exactly one ``restart`` + a second
   ``generate_with_citations`` node and a ``partial`` ``done``.
5. Auto-title: a no-title session is auto-titled from the first question.
6. Refusal path: a low-confidence turn emits a ``verified`` no-citation ``done`` with
   NO ``usage`` event (no generation row), and persists the refusal phrase.

All marked ``@pytest.mark.integration`` (they need the dockerized Postgres for the
hybrid SQL + the ``pathword_test`` schema).
"""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from httpx import ASGITransport
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user
from app.api.v1.routers.chat import get_checkpointer
from app.api.v1.routers.search import get_provider
from app.core.db import get_db_session
from app.llm.models import ModelRole
from app.llm.provider import LLMCallContext, SqlAlchemyLLMCallRecorder
from app.main import create_app
from app.models.audit_log import AuditLog
from app.models.chat import ChatMessage, ChatSession
from app.models.citation import Citation
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.source import Source
from app.models.user import User
from tests.fakes.fake_provider import FakeLLMProvider

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Tiny deterministic corpus (FTS-anchored — same shape as test_research_agent).
# ---------------------------------------------------------------------------

_CORPUS: list[dict[str, str]] = [
    {
        "title": "Marqeta Launches RiskPilot Fraud Detection Suite",
        "doc_type": "product_launch",
        "text": (
            "Marqeta launched RiskPilot, a transaction-level fraud detection product, "
            "on April 12 2026. RiskPilot flags suspected card fraud in under fifty "
            "milliseconds using on-device models."
        ),
    },
    {
        "title": "Marqeta Q1 2026 Earnings Call",
        "doc_type": "earnings_call",
        "text": (
            "On its Q1 2026 earnings call Marqeta reported that RiskPilot adoption "
            "drove a notable increase in interchange revenue across its card programs."
        ),
    },
    {
        "title": "Adyen Expands Embedded Payments in Europe",
        "doc_type": "press_release",
        "text": (
            "Adyen announced an expansion of its embedded payments platform across "
            "several European markets, targeting marketplace and platform businesses."
        ),
    },
]


async def _seed_corpus(session: AsyncSession, provider: FakeLLMProvider) -> None:
    """Insert a source + the tiny corpus (one processed doc + one embedded chunk each)."""
    source = Source(name=f"test-src-{uuid.uuid4()}", source_type="mock", source_key="mock")
    session.add(source)
    await session.flush()

    ctx = LLMCallContext(trace_id=str(uuid.uuid4()), agent="research_agent", node="seed")
    for i, entry in enumerate(_CORPUS):
        doc = Document(
            source_id=source.id,
            doc_type=entry["doc_type"],
            title=entry["title"],
            url=f"https://mock.pathword.local/doc/{i}",
            published_at=datetime(2026, 4, 12, tzinfo=UTC),
            raw_text=entry["text"],
            content_hash=f"{uuid.uuid4().hex}{uuid.uuid4().hex}"[:64],
            language="en",
            status="processed",
            is_synthetic=True,
        )
        session.add(doc)
        await session.flush()

        vectors = await provider.embed(texts=[entry["text"]], ctx=ctx, role=ModelRole.EMBEDDING)
        chunk = DocumentChunk(
            document_id=doc.id,
            chunk_index=0,
            text=entry["text"],
            token_count=max(len(entry["text"].split()), 1),
            embedding=vectors[0],
            section_path="Body",
        )
        session.add(chunk)
        await session.flush()
    await session.flush()


async def _seed_user(session: AsyncSession, *, email: str | None = None) -> User:
    """Insert an analyst user and return it."""
    user = User(
        email=email or f"chat-{uuid.uuid4()}@pathword.test",
        password_hash="x",  # not exercised — auth is overridden in these tests
        full_name="Chat Test User",
        role="analyst",
        is_active=True,
    )
    session.add(user)
    await session.flush()
    return user


# ---------------------------------------------------------------------------
# Canned LLM payloads (keyed agent::node).
# ---------------------------------------------------------------------------


def _rewrite_payload(query: str) -> dict[str, Any]:
    return {
        "standalone_query": query,
        "doc_types": [],
        "competitor_names": [],
        "topics": [],
        "date_from": None,
        "date_to": None,
    }


def _rerank_payload(n: int, *, top_grade: int = 3) -> dict[str, Any]:
    ranking = [{"candidate_index": 0, "relevance": top_grade}]
    ranking += [{"candidate_index": i, "relevance": 1} for i in range(1, n)]
    return {"ranking": ranking}


_SUPPORTED_QUOTE = "RiskPilot flags suspected card fraud in under fifty milliseconds"
_HAPPY_DRAFT = (
    "Marqeta launched RiskPilot, a transaction-level fraud detection product [1].\n"
    "QUOTES:\n"
    f"[1] {_SUPPORTED_QUOTE}\n"
)
_HAPPY_QUERY = "What fraud detection product did Marqeta launch?"


def _happy_fake(session: AsyncSession) -> FakeLLMProvider:
    """A fake driving a verified happy-path turn, recording llm_calls into ``session``.

    The DB-backed recorder (``session=db_session``) writes the ``llm_calls`` rows the
    ``usage`` event reads back from the final ``generate_with_citations`` row.
    """
    return FakeLLMProvider(
        recorder=SqlAlchemyLLMCallRecorder(session=session),
        completions={"research_agent::generate_with_citations": _HAPPY_DRAFT},
        structured={
            "research_agent::rewrite_query": _rewrite_payload(_HAPPY_QUERY),
            "research_agent::rerank": _rerank_payload(len(_CORPUS)),
            "research_agent::verify_citations": {
                "checks": [{"marker": 1, "supported": True, "reason": "verbatim in chunk"}]
            },
        },
    )


_REFUSAL_QUERY = "What did Marqeta announce about quantum computing partnerships?"


def _refusal_fake(session: AsyncSession) -> FakeLLMProvider:
    """A fake driving a low-confidence refusal: rerank grades EVERY candidate 0.

    Mirrors ``test_research_agent.py::test_refusal_on_low_confidence`` — no candidate
    grades ≥ 2, so the agent refuses after rerank and NEVER reaches
    ``generate_with_citations`` (so no generation ``llm_calls`` row, hence no ``usage``
    event). The completion is present but unreachable.
    """
    return FakeLLMProvider(
        recorder=SqlAlchemyLLMCallRecorder(session=session),
        completions={"research_agent::generate_with_citations": "should not be reached"},
        structured={
            "research_agent::rewrite_query": _rewrite_payload(_REFUSAL_QUERY),
            "research_agent::rerank": {
                "ranking": [{"candidate_index": i, "relevance": 0} for i in range(len(_CORPUS))]
            },
        },
    )


# ---------------------------------------------------------------------------
# App-client builder (overrides session / provider / checkpointer / auth).
# ---------------------------------------------------------------------------


def _build_client(
    db_session: AsyncSession,
    *,
    user: User,
    provider: FakeLLMProvider | None = None,
    checkpointer: Any | None = None,
) -> tuple[Any, httpx.AsyncClient]:
    """Build the app + an AsyncClient with the chat dependencies overridden.

    Returns ``(app, client)``; the caller is responsible for ``await client.aclose()``
    and ``app.dependency_overrides.clear()`` (or using the ``_client`` context manager).
    """
    app = create_app()

    async def _override_session() -> AsyncIterator[AsyncSession]:
        yield db_session

    async def _override_user() -> User:
        return user

    app.dependency_overrides[get_db_session] = _override_session
    app.dependency_overrides[get_current_user] = _override_user
    if provider is not None:
        app.dependency_overrides[get_provider] = lambda: provider
    if checkpointer is not None:
        app.dependency_overrides[get_checkpointer] = lambda: checkpointer

    transport = ASGITransport(app=app)
    client = httpx.AsyncClient(transport=transport, base_url="http://test")
    return app, client


def _parse_sse(lines: list[str]) -> list[dict[str, Any]]:
    """Parse SSE ``aiter_lines()`` output into a list of ``{id, event, data}`` frames."""
    frames: list[dict[str, Any]] = []
    cur: dict[str, Any] = {}
    for raw in lines:
        line = raw.rstrip("\r")
        if line == "":
            if cur:
                frames.append(cur)
                cur = {}
            continue
        if line.startswith("id:"):
            cur["id"] = int(line[3:].strip())
        elif line.startswith("event:"):
            cur["event"] = line[6:].strip()
        elif line.startswith("data:"):
            cur["data"] = json.loads(line[5:].strip())
    if cur:
        frames.append(cur)
    return frames


# ---------------------------------------------------------------------------
# 1. Create + list + ownership.
# ---------------------------------------------------------------------------


async def test_create_list_and_ownership(db_session: AsyncSession) -> None:
    """POST creates a session (201, correct shape, langgraph_thread_id set); GET lists
    it; a SECOND user gets 404 SESSION_NOT_FOUND on the first user's session."""
    user = await _seed_user(db_session)
    other = await _seed_user(db_session)

    app, client = _build_client(db_session, user=user)
    try:
        # Create with an explicit title.
        resp = await client.post("/api/v1/chat/sessions", json={"title": "Cross River charter"})
        assert resp.status_code == 201, resp.text
        body = resp.json()
        assert set(body) >= {
            "id",
            "title",
            "userId",
            "messageCount",
            "createdAt",
            "updatedAt",
        }
        assert body["title"] == "Cross River charter"
        assert body["userId"] == str(user.id)
        assert body["messageCount"] == 0
        session_id = body["id"]

        # langgraph_thread_id == the session id (string).
        chat = await db_session.scalar(
            select(ChatSession).where(ChatSession.id == uuid.UUID(session_id))
        )
        assert chat is not None
        assert chat.langgraph_thread_id == session_id

        # Create a second session with NO title → server default.
        resp2 = await client.post("/api/v1/chat/sessions", json={})
        assert resp2.status_code == 201
        assert resp2.json()["title"] == "New conversation"

        # List → both sessions, newest first, owner-scoped.
        resp_list = await client.get("/api/v1/chat/sessions")
        assert resp_list.status_code == 200
        listed = resp_list.json()
        assert len(listed) == 2
        assert {s["id"] for s in listed} == {session_id, resp2.json()["id"]}
    finally:
        await client.aclose()
        app.dependency_overrides.clear()

    # The SECOND user must NOT see the first user's session → 404 SESSION_NOT_FOUND.
    app2, client2 = _build_client(db_session, user=other)
    try:
        resp = await client2.get(f"/api/v1/chat/sessions/{session_id}")
        assert resp.status_code == 404, resp.text
        assert resp.json()["error"]["code"] == "SESSION_NOT_FOUND"
    finally:
        await client2.aclose()
        app2.dependency_overrides.clear()


async def test_post_message_ownership_404(db_session: AsyncSession) -> None:
    """A SECOND user POSTing to ``POST /sessions/{id}/messages`` on the FIRST user's
    session gets 404 SESSION_NOT_FOUND as a PLAIN JSON error — NOT a 200
    ``text/event-stream`` that then errors mid-stream.

    The ownership check runs BEFORE the StreamingResponse starts, so a non-owner never
    opens a stream and never persists a user message into the victim's session."""
    await _seed_corpus(db_session, FakeLLMProvider())
    user = await _seed_user(db_session)
    other = await _seed_user(db_session)

    # First user creates a session.
    app, client = _build_client(db_session, user=user)
    try:
        session_id = (await client.post("/api/v1/chat/sessions", json={"title": "T"})).json()["id"]
    finally:
        await client.aclose()
        app.dependency_overrides.clear()

    # Second user POSTs a message to it → 404 JSON error, no stream, no leaked message.
    app2, client2 = _build_client(
        db_session, user=other, provider=_happy_fake(db_session), checkpointer=MemorySaver()
    )
    try:
        resp_post = await client2.post(
            f"/api/v1/chat/sessions/{session_id}/messages",
            json={"content": "leak attempt"},
        )
        assert resp_post.status_code == 404, resp_post.text
        assert not resp_post.headers["content-type"].startswith("text/event-stream")
        assert resp_post.json()["error"]["code"] == "SESSION_NOT_FOUND"
    finally:
        await client2.aclose()
        app2.dependency_overrides.clear()

    # No user message leaked into the first user's session from the rejected POST.
    leaked = (
        await db_session.execute(
            select(func.count())
            .select_from(ChatMessage)
            .where(ChatMessage.session_id == uuid.UUID(session_id))
        )
    ).scalar_one()
    assert leaked == 0, leaked


# ---------------------------------------------------------------------------
# 1b. Delete (§7.5.3) — owner-only, cascading, audited.
# ---------------------------------------------------------------------------


async def test_delete_session_owner_cascades_and_audits(db_session: AsyncSession) -> None:
    """Owner DELETE → 204; the session, its messages, and their citations are gone, and
    a ``chat.session.deleted`` audit row is written (§7.5.3, §13.4)."""
    await _seed_corpus(db_session, FakeLLMProvider())
    user = await _seed_user(db_session)
    doc = await db_session.scalar(select(Document).limit(1))
    assert doc is not None

    app, client = _build_client(db_session, user=user)
    try:
        session_id = (await client.post("/api/v1/chat/sessions", json={"title": "Doomed"})).json()[
            "id"
        ]

        # A message + a citation hanging off it, to prove the DB-level cascade.
        msg = ChatMessage(session_id=uuid.UUID(session_id), role="assistant", content="hi [1]")
        db_session.add(msg)
        await db_session.flush()
        db_session.add(Citation(chat_message_id=msg.id, document_id=doc.id, marker=1, quote="q"))
        await db_session.flush()

        resp = await client.delete(f"/api/v1/chat/sessions/{session_id}")
        assert resp.status_code == 204, resp.text
        assert resp.content == b""
    finally:
        await client.aclose()
        app.dependency_overrides.clear()

    # The session is gone, and its messages + citations cascaded out.
    gone = await db_session.scalar(
        select(ChatSession).where(ChatSession.id == uuid.UUID(session_id))
    )
    assert gone is None
    msg_count = (
        await db_session.execute(
            select(func.count())
            .select_from(ChatMessage)
            .where(ChatMessage.session_id == uuid.UUID(session_id))
        )
    ).scalar_one()
    assert msg_count == 0
    cit_count = (
        await db_session.execute(
            select(func.count()).select_from(Citation).where(Citation.chat_message_id == msg.id)
        )
    ).scalar_one()
    assert cit_count == 0

    # The deletion was audited (chat.session.deleted, owned by the caller).
    audit = await db_session.scalar(
        select(AuditLog).where(AuditLog.action == "chat.session.deleted")
    )
    assert audit is not None
    assert str(audit.resource_id) == session_id
    assert audit.user_id == user.id


async def test_delete_session_non_owner_404(db_session: AsyncSession) -> None:
    """A non-owner — including admin — DELETE gets 404 SESSION_NOT_FOUND; the session
    survives and no audit row is written (§7.2.2 owner-only isolation)."""
    user = await _seed_user(db_session)
    admin = User(
        email=f"admin-{uuid.uuid4()}@pathword.test",
        password_hash="x",
        full_name="Avery Admin",
        role="admin",
        is_active=True,
    )
    db_session.add(admin)
    await db_session.flush()

    app, client = _build_client(db_session, user=user)
    try:
        session_id = (await client.post("/api/v1/chat/sessions", json={"title": "Mine"})).json()[
            "id"
        ]
    finally:
        await client.aclose()
        app.dependency_overrides.clear()

    # Admin (a non-owner) is denied with 404, not 403 — existence must not leak.
    app2, client2 = _build_client(db_session, user=admin)
    try:
        resp = await client2.delete(f"/api/v1/chat/sessions/{session_id}")
        assert resp.status_code == 404, resp.text
        assert resp.json()["error"]["code"] == "SESSION_NOT_FOUND"
    finally:
        await client2.aclose()
        app2.dependency_overrides.clear()

    # The session survives and the rejected delete was NOT audited.
    survives = await db_session.scalar(
        select(ChatSession).where(ChatSession.id == uuid.UUID(session_id))
    )
    assert survives is not None
    audit = await db_session.scalar(
        select(AuditLog).where(AuditLog.action == "chat.session.deleted")
    )
    assert audit is None


# ---------------------------------------------------------------------------
# 2. SSE happy path.
# ---------------------------------------------------------------------------


async def test_sse_happy_path(db_session: AsyncSession) -> None:
    """A streamed message yields node → token → citation → usage → done with strictly
    increasing ``id:``, and the user message is persisted independently."""
    await _seed_corpus(db_session, FakeLLMProvider())
    user = await _seed_user(db_session)
    provider = _happy_fake(db_session)

    app, client = _build_client(
        db_session, user=user, provider=provider, checkpointer=MemorySaver()
    )
    try:
        # Create a session first.
        sess = (await client.post("/api/v1/chat/sessions", json={"title": "T"})).json()
        session_id = sess["id"]

        # Stream the turn.
        lines: list[str] = []
        async with client.stream(
            "POST",
            f"/api/v1/chat/sessions/{session_id}/messages",
            json={"content": _HAPPY_QUERY},
        ) as resp:
            assert resp.status_code == 200, resp.text
            assert resp.headers["content-type"].startswith("text/event-stream")
            async for line in resp.aiter_lines():
                lines.append(line)
    finally:
        await client.aclose()
        app.dependency_overrides.clear()

    frames = _parse_sse(lines)
    events = [f["event"] for f in frames]

    # The expected event SEQUENCE is present in order.
    assert "node" in events
    assert "token" in events
    assert "citation" in events
    assert "usage" in events
    assert "done" in events
    assert "error" not in events, frames

    # node events cover at least the spine nodes.
    node_names = [f["data"]["node"] for f in frames if f["event"] == "node"]
    assert {
        "rewrite_query",
        "retrieve",
        "rerank",
        "generate_with_citations",
        "verify_citations",
    } <= set(node_names), node_names

    # token then citation then usage then done, in that relative order.
    first_token = events.index("token")
    first_citation = events.index("citation")
    usage_idx = events.index("usage")
    done_idx = events.index("done")
    assert first_token < first_citation < usage_idx < done_idx

    # usage payload has the §7.5.2 fields.
    usage = next(f["data"] for f in frames if f["event"] == "usage")
    assert set(usage) == {"model", "promptTokens", "completionTokens", "costUsd", "latencyMs"}
    assert usage["model"]
    assert isinstance(usage["promptTokens"], int)
    assert isinstance(usage["costUsd"], (int, float))
    assert isinstance(usage["latencyMs"], int)

    # done payload.
    done = next(f["data"] for f in frames if f["event"] == "done")
    assert done["messageId"]
    assert done["sessionId"] == session_id
    assert done["verificationStatus"] == "verified"
    assert isinstance(done["suggestedQuestions"], list)

    # id: numbers are strictly increasing 1..n.
    ids = [f["id"] for f in frames]
    assert ids == list(range(1, len(ids) + 1)), ids

    # The user message was persisted (and is a distinct role='user' row).
    user_count = (
        await db_session.execute(
            select(func.count())
            .select_from(ChatMessage)
            .where(ChatMessage.session_id == uuid.UUID(session_id))
            .where(ChatMessage.role == "user")
        )
    ).scalar_one()
    assert user_count == 1
    assistant_count = (
        await db_session.execute(
            select(func.count())
            .select_from(ChatMessage)
            .where(ChatMessage.session_id == uuid.UUID(session_id))
            .where(ChatMessage.role == "assistant")
        )
    ).scalar_one()
    assert assistant_count == 1


# ---------------------------------------------------------------------------
# 3. Read-back: GET /{id} matches the stream.
# ---------------------------------------------------------------------------


async def test_read_back_matches_stream(db_session: AsyncSession) -> None:
    """After the turn, GET /{id} returns the user + assistant messages in order with
    resolved citations (index/publishedAt/excerpt) matching the streamed citations."""
    await _seed_corpus(db_session, FakeLLMProvider())
    user = await _seed_user(db_session)
    provider = _happy_fake(db_session)

    app, client = _build_client(
        db_session, user=user, provider=provider, checkpointer=MemorySaver()
    )
    try:
        session_id = (await client.post("/api/v1/chat/sessions", json={"title": "T"})).json()["id"]

        streamed_citations: list[dict[str, Any]] = []
        async with client.stream(
            "POST",
            f"/api/v1/chat/sessions/{session_id}/messages",
            json={"content": _HAPPY_QUERY},
        ) as resp:
            lines = [line async for line in resp.aiter_lines()]
        for frame in _parse_sse(lines):
            if frame["event"] == "citation":
                streamed_citations.append(frame["data"])
        assert streamed_citations, "expected at least one streamed citation"

        # Read back.
        detail = (await client.get(f"/api/v1/chat/sessions/{session_id}")).json()
    finally:
        await client.aclose()
        app.dependency_overrides.clear()

    msgs = detail["messages"]
    # Exactly the two turn messages, one user + one assistant. (The read-back orders by
    # created_at, which is distinct per row in production where each turn commits in its
    # own transaction; under the single-transaction test harness all rows share one
    # transaction-fixed now(), so we assert membership + linkage rather than a
    # sub-second positional order the DB cannot provide inside one transaction.)
    assert {m["role"] for m in msgs} == {"user", "assistant"}, msgs
    by_role = {m["role"]: m for m in msgs}
    assert by_role["user"]["content"] == _HAPPY_QUERY

    assistant = by_role["assistant"]
    cites = assistant["citations"]
    assert cites, assistant
    # Each persisted citation carries the §7.5.2 shape.
    for c in cites:
        assert set(c) >= {
            "index",
            "documentId",
            "chunkId",
            "title",
            "url",
            "publishedAt",
            "excerpt",
        }
        assert c["publishedAt"]
        assert c["excerpt"]

    # The persisted citations MATCH the streamed ones (same index + documentId).
    streamed_keys = {(c["index"], c["documentId"]) for c in streamed_citations}
    persisted_keys = {(c["index"], c["documentId"]) for c in cites}
    assert streamed_keys == persisted_keys

    # verification block surfaced on the assistant message.
    assert assistant["verification"]["verificationStatus"] == "verified"


# ---------------------------------------------------------------------------
# 4. Restart path (bogus citation → one regen → partial).
# ---------------------------------------------------------------------------


async def test_sse_restart_on_bogus_citation(db_session: AsyncSession) -> None:
    """A bogus citation the verifier rejects yields exactly one ``restart``
    (reason=citation_repair), a SECOND generate_with_citations node, and a ``partial``
    ``done``."""
    await _seed_corpus(db_session, FakeLLMProvider())
    user = await _seed_user(db_session)

    query = "What fraud detection product did Marqeta launch and how did it affect revenue?"
    bogus_quote = "RiskPilot reduced chargebacks by exactly forty-two percent worldwide."
    draft = (
        "Marqeta launched RiskPilot, a fraud detection product [1]. "
        "It cut industry chargebacks dramatically [2].\n"
        "QUOTES:\n"
        f"[1] {_SUPPORTED_QUOTE}\n"
        f"[2] {bogus_quote}\n"
    )
    provider = FakeLLMProvider(
        recorder=SqlAlchemyLLMCallRecorder(session=db_session),
        completions={"research_agent::generate_with_citations": draft},
        structured={
            "research_agent::rewrite_query": _rewrite_payload(query),
            "research_agent::rerank": _rerank_payload(len(_CORPUS)),
            "research_agent::verify_citations": {
                "checks": [
                    {"marker": 1, "supported": True, "reason": "stated in the chunk"},
                    {"marker": 2, "supported": False, "reason": "not in the chunk"},
                ]
            },
        },
    )

    app, client = _build_client(
        db_session, user=user, provider=provider, checkpointer=MemorySaver()
    )
    try:
        session_id = (await client.post("/api/v1/chat/sessions", json={"title": "T"})).json()["id"]
        async with client.stream(
            "POST",
            f"/api/v1/chat/sessions/{session_id}/messages",
            json={"content": query},
        ) as resp:
            assert resp.status_code == 200, resp.text
            lines = [line async for line in resp.aiter_lines()]
    finally:
        await client.aclose()
        app.dependency_overrides.clear()

    frames = _parse_sse(lines)
    events = [f["event"] for f in frames]

    # Exactly one restart, reason=citation_repair.
    restarts = [f for f in frames if f["event"] == "restart"]
    assert len(restarts) == 1, frames
    assert restarts[0]["data"]["reason"] == "citation_repair"

    # A SECOND generate_with_citations node event follows the restart.
    restart_idx = events.index("restart")
    gen_nodes_after = [
        i
        for i, f in enumerate(frames)
        if i > restart_idx
        and f["event"] == "node"
        and f["data"]["node"] == "generate_with_citations"
    ]
    assert gen_nodes_after, frames

    # Terminal done is partial.
    done = next(f["data"] for f in frames if f["event"] == "done")
    assert done["verificationStatus"] == "partial", done

    # id: strictly increasing.
    ids = [f["id"] for f in frames]
    assert ids == list(range(1, len(ids) + 1)), ids


# ---------------------------------------------------------------------------
# 5. Auto-title from the first question.
# ---------------------------------------------------------------------------


async def test_auto_title_from_first_turn(db_session: AsyncSession) -> None:
    """A session created with no title is auto-titled from the first question after the
    first answered turn (not left as 'New conversation')."""
    await _seed_corpus(db_session, FakeLLMProvider())
    user = await _seed_user(db_session)
    provider = _happy_fake(db_session)

    app, client = _build_client(
        db_session, user=user, provider=provider, checkpointer=MemorySaver()
    )
    try:
        session_id = (await client.post("/api/v1/chat/sessions", json={})).json()["id"]
        # Default title before the turn.
        assert (await client.get(f"/api/v1/chat/sessions/{session_id}")).json()["title"] == (
            "New conversation"
        )

        async with client.stream(
            "POST",
            f"/api/v1/chat/sessions/{session_id}/messages",
            json={"content": _HAPPY_QUERY},
        ) as resp:
            _ = [line async for line in resp.aiter_lines()]

        detail = (await client.get(f"/api/v1/chat/sessions/{session_id}")).json()
    finally:
        await client.aclose()
        app.dependency_overrides.clear()

    assert detail["title"] != "New conversation", detail["title"]
    # The auto-title is derived from the question (a prefix of it, since it is short).
    assert detail["title"] == _HAPPY_QUERY


# ---------------------------------------------------------------------------
# 6. Refusal path: a verified no-citation done with NO usage event.
# ---------------------------------------------------------------------------


async def test_sse_refusal_emits_no_usage_event(db_session: AsyncSession) -> None:
    """A low-confidence (refusal) turn completes with a ``verified`` no-citation
    ``done`` and emits NO ``usage`` event.

    Rerank grades every candidate 0, so the agent refuses after rerank and never reaches
    ``generate_with_citations`` — there is no generation ``llm_calls`` row, so
    ``run_research`` skips the ``usage`` event (rather than failing). The stream still
    completes (a refusal is a verified, no-citation turn), and the persisted assistant
    message is the refusal phrase with zero citations on read-back."""
    await _seed_corpus(db_session, FakeLLMProvider())
    user = await _seed_user(db_session)
    provider = _refusal_fake(db_session)

    app, client = _build_client(
        db_session, user=user, provider=provider, checkpointer=MemorySaver()
    )
    try:
        session_id = (await client.post("/api/v1/chat/sessions", json={"title": "T"})).json()["id"]
        async with client.stream(
            "POST",
            f"/api/v1/chat/sessions/{session_id}/messages",
            json={"content": _REFUSAL_QUERY},
        ) as resp:
            assert resp.status_code == 200, resp.text
            assert resp.headers["content-type"].startswith("text/event-stream")
            lines = [line async for line in resp.aiter_lines()]

        detail = (await client.get(f"/api/v1/chat/sessions/{session_id}")).json()
    finally:
        await client.aclose()
        app.dependency_overrides.clear()

    frames = _parse_sse(lines)
    events = [f["event"] for f in frames]

    # (a) A done event, verificationStatus=verified, and ZERO citation events.
    assert "done" in events, frames
    assert "error" not in events, frames
    assert "citation" not in events, frames
    done = next(f["data"] for f in frames if f["event"] == "done")
    assert done["verificationStatus"] == "verified", done
    assert done["sessionId"] == session_id

    # (b) NO usage event (the generation row never existed → run_research skips it).
    assert "usage" not in events, frames

    # id: numbers are still strictly increasing 1..n (a complete, well-formed stream).
    ids = [f["id"] for f in frames]
    assert ids == list(range(1, len(ids) + 1)), ids

    # (c) The persisted assistant message is the refusal phrase, with zero citations.
    msgs = detail["messages"]
    by_role = {m["role"]: m for m in msgs}
    assert by_role["user"]["content"] == _REFUSAL_QUERY
    assistant = by_role["assistant"]
    assert assistant["content"].startswith("Not found in monitored sources.")
    assert assistant["citations"] == [], assistant
