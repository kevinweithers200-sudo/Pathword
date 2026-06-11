"""Chat request/response schemas for ``/api/v1/chat`` (§7.5, P3.7).

All schemas inherit :class:`ApiModel` for camelCase wire serialization. These
models cover the JSON (non-streaming) endpoints — session create / list / detail
(§7.5.1, the read-back of §7.5.2). The SSE stream of
``POST /chat/sessions/{id}/messages`` is hand-framed in the router (its events are
the canonical §7.5.2 vocabulary, not Pydantic models), so the only schema it needs
is the request body :class:`CreateMessageRequest`.

Request hierarchy
-----------------
``CreateSessionRequest`` — optional ``title`` (auto-titled from the first turn when
omitted, §7.5.1).
``CreateMessageRequest`` — the user's ``content`` (the new question; §7.5.2).

Response hierarchy
------------------
``SessionSummary`` — the §7.5.1 session shape (``id`` / ``title`` / ``userId`` /
``messageCount`` / ``createdAt`` / ``updatedAt``), returned by create + list.
``SessionDetail`` — a session plus its ordered ``messages`` (the §7.5.2 read-back),
each :class:`MessageDetail` carrying its ``citations`` (assistant turns) and
``verification`` block.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import Field

from app.schemas.common import ApiModel

# Maximum question length (mirrors the §NFR-2 /search query guard).
_MAX_CONTENT_LEN = 2000


class CreateSessionRequest(ApiModel):
    """``POST /api/v1/chat/sessions`` request body (§7.5.1).

    ``title`` is optional; when omitted the session is created with the server
    default ``'New conversation'`` and auto-titled from the first answered turn's
    question (the MVP question-derived truncation, §7.5.1).
    """

    title: str | None = Field(default=None, max_length=200)


class CreateMessageRequest(ApiModel):
    """``POST /api/v1/chat/sessions/{id}/messages`` request body (§7.5.2).

    ``content`` is the user's new question; it is persisted to ``chat_messages``
    immediately (before streaming) and fed to the research_agent as the turn input.
    """

    content: str = Field(min_length=1, max_length=_MAX_CONTENT_LEN)


class SessionSummary(ApiModel):
    """One chat session in the §7.5.1 create / list shape.

    ``message_count`` is the number of ``chat_messages`` rows for the session
    (``0`` immediately after create). ``created_at`` / ``updated_at`` come from the
    ``TimestampMixin`` columns.
    """

    id: uuid.UUID
    title: str
    user_id: uuid.UUID
    message_count: int
    created_at: datetime
    updated_at: datetime


class CitationDetail(ApiModel):
    """A resolved citation in the §7.5.2 citation shape (the read-back).

    Mirrors the SSE ``citation`` event payload exactly: ``index`` (the dense marker),
    ``documentId`` / ``chunkId`` / ``title`` / ``url`` / ``publishedAt`` / ``excerpt``
    (the verbatim quote). Built from :class:`~app.rag.citations.ResolvedCitation`.
    """

    index: int
    document_id: uuid.UUID
    chunk_id: uuid.UUID | None = None
    title: str
    url: str | None = None
    published_at: str
    excerpt: str


class MessageDetail(ApiModel):
    """One message in a session-detail read-back (§7.5.2).

    ``role`` is ``'user'`` | ``'assistant'`` | ``'system'``. ``citations`` is the
    resolved citation list (empty for user/system rows and for a refusal);
    ``verification`` is the assistant message's ``retrieval_meta`` block (the
    ``verificationStatus`` / dropped / repaired / refused fields), ``None`` for
    non-assistant rows.
    """

    id: uuid.UUID
    role: str
    content: str
    created_at: datetime
    citations: list[CitationDetail] = Field(default_factory=list)
    verification: dict | None = None


class SessionDetail(ApiModel):
    """``GET /api/v1/chat/sessions/{id}`` response (§7.5.2 read-back).

    The session summary fields plus the full ordered ``messages`` list (created_at
    ascending), each with its resolved citations + verification block. Proves the
    persisted state matches what the SSE stream delivered.
    """

    id: uuid.UUID
    title: str
    user_id: uuid.UUID
    message_count: int
    created_at: datetime
    updated_at: datetime
    messages: list[MessageDetail] = Field(default_factory=list)


__all__ = [
    "CreateSessionRequest",
    "CreateMessageRequest",
    "SessionSummary",
    "CitationDetail",
    "MessageDetail",
    "SessionDetail",
]
