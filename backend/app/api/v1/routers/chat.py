"""Chat router: sessions + the SSE streaming turn (§7.5, P3.7).

Four endpoints, all owner-only per the §7.2.2 isolation rule (a non-owner —
**including admin** — gets ``404 SESSION_NOT_FOUND``, never 403, so a session's
existence never leaks):

- ``POST /api/v1/chat/sessions`` (§7.5.1) → 201; create a session for the caller.
  The session id doubles as the LangGraph checkpointer ``thread_id`` (set on
  ``langgraph_thread_id``), matching how the research_agent keys multi-turn state.
- ``GET /api/v1/chat/sessions`` → 200; the caller's sessions, newest first, each
  with a ``messageCount``.
- ``GET /api/v1/chat/sessions/{id}`` (§7.5.2 read-back) → 200; the session plus its
  messages in ``created_at`` order, assistant messages carrying their resolved
  ``citations`` + the ``verification`` block. This proves persisted state matches
  the stream.
- ``POST /api/v1/chat/sessions/{id}/messages`` (§7.5.2) → SSE ``text/event-stream``.
  Persists the user message immediately, then streams the research_agent turn,
  mapping each :data:`~app.agents.research_agent.ResearchEvent` to the canonical
  §7.5.2 SSE frame (``id:`` sequence + ``event:`` name + compact JSON ``data:``).

- ``DELETE /api/v1/chat/sessions/{id}`` (§7.5.3) → 204; delete the caller's own
  session, cascading to its ``chat_messages`` and their ``citations`` (DB-level
  ``ON DELETE CASCADE``), and writing an ``audit_log`` row. The orphaned LangGraph
  checkpointer thread is reaped by the ``prune_orphaned_checkpoints`` cron (§7.5.3),
  so no inline thread teardown is needed here.

Provider + checkpointer wiring
------------------------------
The streaming turn needs the app's :class:`~app.llm.provider.LLMProvider` (the
``get_provider`` dependency the search router defines, wired to a sessionmaker-backed
recorder so partial ``llm_calls`` survive a disconnected request) and the lifespan
:class:`~langgraph.checkpoint.postgres.aio.AsyncPostgresSaver` (``app.state.checkpointer``,
reused per request via :func:`get_checkpointer` rather than reopened per turn). Tests
override both dependencies just like the search router.

Transaction order (§7.5.2, decision G)
---------------------------------------
1. Resolve + ownership-check the session (404 SESSION_NOT_FOUND if missing / not
   owned). 2. Insert the user ``ChatMessage`` and **commit** it immediately (so it
survives even if the stream is later abandoned). 3. Stream via ``run_research`` —
which persists the assistant message + citations and commits at the end (rolling back
the assistant turn on a node error; the already-committed user row survives).
"""

from __future__ import annotations

import json
import uuid
from typing import TYPE_CHECKING, Annotated, Any

import structlog
from fastapi import APIRouter, Depends, Request, Response, status
from fastapi.responses import StreamingResponse
from sqlalchemy import func, select

from app.api.deps import CurrentUser, DbSession
from app.api.v1.routers.search import ProviderDep
from app.core.errors import INTERNAL_ERROR, SESSION_NOT_FOUND, ApiError
from app.models.chat import ChatMessage, ChatSession
from app.rag.citations import resolve_citations
from app.schemas.chat import (
    CitationDetail,
    CreateMessageRequest,
    CreateSessionRequest,
    MessageDetail,
    SessionDetail,
    SessionSummary,
)
from app.services.audit_service import record_audit

if TYPE_CHECKING:
    from langgraph.checkpoint.base import BaseCheckpointSaver

    from app.rag.citations import ResolvedCitation

router = APIRouter()
logger = structlog.get_logger(__name__)

# The server-default session title (§7.5.1). A session still carrying this title
# after its first answered turn is auto-titled from the question (decision E).
_DEFAULT_TITLE = "New conversation"

# Auto-title length cap (decision E): the first ~60 chars of the first question.
_AUTO_TITLE_CHARS = 60


# ---------------------------------------------------------------------------
# Dependencies.
# ---------------------------------------------------------------------------


async def get_checkpointer(request: Request) -> BaseCheckpointSaver:
    """Return the app's LangGraph checkpointer (``app.state.checkpointer``).

    Opened once in :func:`app.main.lifespan` (an
    :class:`~langgraph.checkpoint.postgres.aio.AsyncPostgresSaver`) and reused per
    request so a chat turn does not pay a fresh psycopg connection. Raises 500
    ``INTERNAL_ERROR`` when absent (no DB configured / setup failed) — the same
    explicit-misconfiguration surface the ``get_provider`` dependency uses. Tests
    override this with a ``MemorySaver``.

    Concurrency: the process shares ONE ``AsyncPostgresSaver`` connection. Concurrent
    chat turns are lock-serialized by the saver (it guards every DB op with an internal
    ``asyncio.Lock``), so this is SAFE — concurrent turns never corrupt checkpoint
    state — but they contend on (and serialize through) that single connection, which is
    also a single point of failure. A pooled saver is a Phase 6 production-hardening
    follow-up; do not add pooling here.
    """
    checkpointer: BaseCheckpointSaver | None = getattr(request.app.state, "checkpointer", None)
    if checkpointer is None:
        raise ApiError(
            INTERNAL_ERROR,
            "The conversation store is not available.",
            status=500,
        )
    return checkpointer


CheckpointerDep = Annotated["BaseCheckpointSaver", Depends(get_checkpointer)]


# ---------------------------------------------------------------------------
# Helpers.
# ---------------------------------------------------------------------------


async def _load_owned_session(
    session: DbSession, session_id: uuid.UUID, user: CurrentUser
) -> ChatSession:
    """Load a chat session, enforcing §7.2.2 owner-only isolation.

    Returns the session iff it exists AND is owned by ``user`` (admins included —
    the ownership check is by ``user_id`` only). Otherwise raises 404
    ``SESSION_NOT_FOUND`` (never 403) so a non-owner cannot distinguish "not yours"
    from "does not exist".
    """
    chat = await session.scalar(
        select(ChatSession).where(
            ChatSession.id == session_id,
            ChatSession.user_id == user.id,
        )
    )
    if chat is None:
        raise ApiError(
            SESSION_NOT_FOUND,
            "Chat session not found.",
            status=404,
        )
    return chat


async def _message_count(session: DbSession, session_id: uuid.UUID) -> int:
    """Count the ``chat_messages`` rows for a session."""
    return (
        await session.execute(
            select(func.count())
            .select_from(ChatMessage)
            .where(ChatMessage.session_id == session_id)
        )
    ).scalar_one()


def _summary(chat: ChatSession, message_count: int) -> SessionSummary:
    """Build the §7.5.1 session summary shape."""
    return SessionSummary(
        id=chat.id,
        title=chat.title,
        user_id=chat.user_id,
        message_count=message_count,
        created_at=chat.created_at,
        updated_at=chat.updated_at,
    )


def _citation_detail(c: ResolvedCitation) -> CitationDetail:
    """Map a :class:`ResolvedCitation` to the §7.5.2 citation shape (read-back).

    ``marker`` → ``index`` and ``quote`` → ``excerpt`` (the §7.5.2 renames); the
    rest pass through. Shared by the read-back endpoint and the SSE framing so the
    persisted shape and the streamed shape are identical.
    """
    return CitationDetail(
        index=c.marker,
        document_id=c.documentId,
        chunk_id=c.chunkId,
        title=c.title,
        url=c.url,
        published_at=c.publishedAt,
        excerpt=c.quote,
    )


def _citation_event_data(c: ResolvedCitation) -> dict[str, Any]:
    """Build the §7.5.2 SSE ``citation`` data object (uuids as str)."""
    return {
        "index": c.marker,
        "documentId": str(c.documentId),
        "chunkId": str(c.chunkId) if c.chunkId is not None else None,
        "title": c.title,
        "url": c.url,
        "publishedAt": c.publishedAt,
        "excerpt": c.quote,
    }


def _auto_title(question: str) -> str:
    """Derive a session title from the first question (decision E, MVP).

    The stripped question truncated to ``_AUTO_TITLE_CHARS`` characters, with an
    ellipsis when longer. No gpt-5-mini call (the §7.5.1 auto-title is interpreted
    as a cheap question-derived truncation for the MVP). Never empty (the messages
    endpoint validates ``content`` is non-empty).
    """
    stripped = question.strip()
    if len(stripped) <= _AUTO_TITLE_CHARS:
        return stripped
    return stripped[:_AUTO_TITLE_CHARS].rstrip() + "…"


def _sse_frame(seq: int, event: str, data: dict[str, Any]) -> str:
    """Render one §7.5.2 SSE frame: ``id: <n>\\nevent: <name>\\ndata: <json>\\n\\n``.

    ``data`` is compact JSON (no spaces) on a single line; ``id`` is the monotonic
    sequence number enabling ``Last-Event-ID`` resume. ``ensure_ascii=False`` ships
    literal UTF-8 token deltas on the wire (not ``\\uXXXX`` escapes) — correct for a
    ``text/event-stream`` response, whose charset is UTF-8 by definition.
    """
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    return f"id: {seq}\nevent: {event}\ndata: {payload}\n\n"


# ---------------------------------------------------------------------------
# Endpoints.
# ---------------------------------------------------------------------------


@router.post(
    "/sessions",
    response_model=SessionSummary,
    status_code=status.HTTP_201_CREATED,
    summary="Create a chat session (§7.5.1)",
)
async def create_session(
    body: CreateSessionRequest,
    session: DbSession,
    user: CurrentUser,
) -> SessionSummary:
    """Create a chat session owned by the caller (§7.5.1).

    ``title`` is optional — omitted leaves the server default ``'New conversation'``,
    which the first answered turn auto-titles (decision E). The session id doubles as
    the LangGraph checkpointer ``thread_id`` (set on ``langgraph_thread_id``), so
    conversational state survives backend restarts and the research_agent keys
    multi-turn history on it. ``messageCount`` is 0 for a fresh session.
    """
    chat = ChatSession(
        user_id=user.id,
        langgraph_thread_id="",  # set to the row id once it is assigned (below)
    )
    if body.title is not None:
        chat.title = body.title
    session.add(chat)
    await session.flush()  # assign chat.id

    # thread_id == session id (string), matching how run_research keys the thread.
    chat.langgraph_thread_id = str(chat.id)
    # §13.4: record the session creation in the same transaction. The first-message
    # topic summary is deliberately NOT stored here — content stays in chat_messages.
    record_audit(
        session,
        action="chat.session.create",
        resource_type="chat_session",
        user_id=user.id,
        resource_id=chat.id,
        detail={},
    )
    await session.commit()
    await session.refresh(chat)

    return _summary(chat, message_count=0)


@router.get(
    "/sessions",
    response_model=list[SessionSummary],
    summary="List the caller's chat sessions",
)
async def list_sessions(
    session: DbSession,
    user: CurrentUser,
) -> list[SessionSummary]:
    """List the caller's chat sessions, newest first, each with a ``messageCount``.

    Owner-scoped by ``user_id`` (a user never sees another user's sessions).
    ``messageCount`` is computed per session via a correlated count.
    """
    rows = (
        (
            await session.execute(
                select(ChatSession)
                .where(ChatSession.user_id == user.id)
                .order_by(ChatSession.created_at.desc())
            )
        )
        .scalars()
        .all()
    )
    summaries: list[SessionSummary] = []
    for chat in rows:
        count = await _message_count(session, chat.id)
        summaries.append(_summary(chat, message_count=count))
    return summaries


@router.get(
    "/sessions/{session_id}",
    response_model=SessionDetail,
    summary="Get a chat session and its messages (§7.5.2 read-back)",
)
async def get_session(
    session_id: uuid.UUID,
    session: DbSession,
    user: CurrentUser,
) -> SessionDetail:
    """Return the session plus its messages in ``created_at`` order (§7.5.2 read-back).

    Owner-only (404 SESSION_NOT_FOUND otherwise). Each assistant message carries its
    resolved ``citations`` (via :func:`~app.rag.citations.resolve_citations`, mapped
    to the §7.5.2 ``index``/``excerpt``/``publishedAt`` shape) and its ``verification``
    block (the ``retrieval_meta`` JSONB). User/system rows have no citations and a
    ``None`` verification. This is the read-back proving the persisted state matches
    the stream.
    """
    chat = await _load_owned_session(session, session_id, user)

    rows = (
        (
            await session.execute(
                select(ChatMessage)
                .where(ChatMessage.session_id == chat.id)
                .order_by(ChatMessage.created_at, ChatMessage.id)
            )
        )
        .scalars()
        .all()
    )

    messages: list[MessageDetail] = []
    for msg in rows:
        citations: list[CitationDetail] = []
        verification: dict[str, Any] | None = None
        if msg.role == "assistant":
            resolved = await resolve_citations(session, msg.id)
            citations = [_citation_detail(c) for c in resolved]
            verification = msg.retrieval_meta or None
        messages.append(
            MessageDetail(
                id=msg.id,
                role=msg.role,
                content=msg.content,
                created_at=msg.created_at,
                citations=citations,
                verification=verification,
            )
        )

    return SessionDetail(
        id=chat.id,
        title=chat.title,
        user_id=chat.user_id,
        message_count=len(rows),
        created_at=chat.created_at,
        updated_at=chat.updated_at,
        messages=messages,
    )


@router.post(
    "/sessions/{session_id}/messages",
    summary="Post a message and stream the research_agent turn (§7.5.2 SSE)",
)
async def create_message(
    session_id: uuid.UUID,
    body: CreateMessageRequest,
    request: Request,
    session: DbSession,
    user: CurrentUser,
    provider: ProviderDep,
    checkpointer: CheckpointerDep,
) -> Response:
    """Persist the user message, then stream the research_agent turn as SSE (§7.5.2).

    Owner-only: the 404 SESSION_NOT_FOUND check happens BEFORE any streaming starts
    (so a non-owner never opens a stream). Then (decision G):

    1. Insert the user ``ChatMessage(role='user')`` and **commit** it immediately
       (§7.5.2 "persisted immediately") — it survives even if the stream is abandoned.
    2. Stream via ``run_research`` (with a fresh ``uuid4`` trace id, the lifespan
       checkpointer, and ``thread_id == session_id``), mapping each ResearchEvent to
       its §7.5.2 SSE frame with a monotonically increasing ``id:`` (from 1).

    Disconnect (decision F): the generator checks ``request.is_disconnected()`` each
    iteration and, on disconnect, ``aclose()``s the ``run_research`` generator to
    cancel the LangGraph run. Partial ``llm_calls`` still survive because the
    provider's recorder commits each row in its own session (independent of this
    request's transaction).

    Auto-title (decision E): after a successful turn (a ``done`` event), if the
    session still carries the default title it is set to a question-derived
    truncation and committed.
    """
    # 1. Ownership check BEFORE streaming — a non-owner must never open a stream.
    chat = await _load_owned_session(session, session_id, user)

    content = body.content

    # 2. Persist the user message immediately and commit it (decision G step 2).
    user_message = ChatMessage(session_id=chat.id, role="user", content=content)
    session.add(user_message)
    await session.commit()

    trace_id = str(uuid.uuid4())

    async def _event_stream() -> Any:
        # Imported here so the router import stays light (research_agent pulls in
        # LangGraph). The generator owns the stream→SSE translation + disconnect.
        from app.agents.research_agent import run_research

        seq = 0
        reached_done = False
        gen = run_research(
            provider,
            session,
            query=content,
            session_id=str(chat.id),
            user_id=str(user.id),
            checkpointer=checkpointer,
            trace_id=trace_id,
        )
        try:
            async for kind, payload in gen:
                # Client gone (decision F): stop pulling from the graph and cancel it.
                if await request.is_disconnected():
                    await logger.ainfo("chat.stream_disconnected", session_id=str(chat.id))
                    break
                seq += 1
                if kind == "node":
                    yield _sse_frame(seq, "node", {"node": payload})
                elif kind == "token":
                    yield _sse_frame(seq, "token", {"delta": payload})
                elif kind == "restart":
                    yield _sse_frame(seq, "restart", {"reason": payload.get("reason")})
                elif kind == "citation":
                    yield _sse_frame(seq, "citation", _citation_event_data(payload))
                elif kind == "usage":
                    yield _sse_frame(seq, "usage", payload)
                elif kind == "done":
                    reached_done = True
                    yield _sse_frame(seq, "done", payload)
                elif kind == "error":
                    yield _sse_frame(seq, "error", payload)
                else:  # pragma: no cover — defensive: an unknown event is dropped.
                    seq -= 1
        finally:
            # Cancel the underlying LangGraph run on early exit (disconnect / error).
            await gen.aclose()

        # Auto-title (decision E): only after a fully successful turn, and only if the
        # session still carries the server default title. A cheap question-derived
        # truncation (no gpt-5-mini call). Done after streaming so it never blocks the
        # first token.
        if reached_done and chat.title == _DEFAULT_TITLE:
            chat.title = _auto_title(content)
            await session.commit()

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.delete(
    "/sessions/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a chat session and its messages (§7.5.3)",
)
async def delete_session(
    session_id: uuid.UUID,
    session: DbSession,
    user: CurrentUser,
) -> Response:
    """Delete the caller's own chat session (§7.5.3).

    Owner-only like every ``/chat/sessions/{id}*`` route: a non-owner — **including
    admin** — gets ``404 SESSION_NOT_FOUND`` (never 403), so a session's existence
    never leaks. Deleting the row cascades to its ``chat_messages`` and their
    ``citations`` (DB ``ON DELETE CASCADE``); ``citations`` already persisted on other
    artifacts (briefings/insights) are untouched. The LangGraph checkpointer thread
    orphaned by the deletion is reaped by the ``prune_orphaned_checkpoints`` cron
    (§7.5.3), so there is no inline thread teardown. Writes an ``audit_log`` row
    (``chat.session.deleted``) in the same transaction as the delete.
    """
    chat = await _load_owned_session(session, session_id, user)
    record_audit(
        session,
        action="chat.session.deleted",
        resource_type="chat_session",
        user_id=user.id,
        resource_id=chat.id,
        detail={"title": chat.title},
    )
    await session.delete(chat)
    await session.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


__all__: list[str] = ["router", "get_checkpointer"]
