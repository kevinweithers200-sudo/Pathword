"""``citations`` table (Section 5.3, Conversation/citation)."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from sqlalchemy import CheckConstraint, ForeignKey, Index, Integer, text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base, TimestampMixin, uuid_pk

if TYPE_CHECKING:
    from app.models.document import Document
    from app.models.document_chunk import DocumentChunk


class Citation(TimestampMixin, Base):
    __tablename__ = "citations"
    __table_args__ = (
        CheckConstraint(
            "num_nonnulls(chat_message_id, briefing_id, insight_id) = 1",
            name="ck_citations_one_parent",
        ),
        Index("ix_citations_document_id", "document_id"),
        Index(
            "ix_citations_chat_message_id",
            "chat_message_id",
            postgresql_where=text("chat_message_id IS NOT NULL"),
        ),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    chat_message_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("chat_messages.id", ondelete="CASCADE"), nullable=True
    )
    briefing_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("briefings.id", ondelete="CASCADE"), nullable=True
    )
    insight_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("insights.id", ondelete="CASCADE"), nullable=True
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    chunk_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("document_chunks.id", ondelete="SET NULL"), nullable=True
    )
    marker: Mapped[int] = mapped_column(Integer, nullable=False)
    quote: Mapped[str] = mapped_column(nullable=False, server_default=text("''"))

    # Relationships used by the citation resolver (app/rag/citations.py).
    # ``lazy="raise"`` forces explicit eager-loading (joinedload) rather than
    # silently issuing N+1 queries in an async context where implicit lazy loads
    # would raise a MissingGreenlet error anyway.
    document: Mapped[Document] = relationship(
        "Document",
        foreign_keys=[document_id],
        lazy="raise",
    )
    chunk: Mapped[DocumentChunk | None] = relationship(
        "DocumentChunk",
        foreign_keys=[chunk_id],
        lazy="raise",
    )
