"""``documents`` table (Section 5.3, Document pipeline tables).

Immutability of ``raw_text``/``content_hash`` and the version/supersedes chain
are enforced in-database by the ``documents_immutable_content`` trigger and the
``ck_documents_*`` constraints (migration 0002).
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    CHAR,
    Boolean,
    CheckConstraint,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import (
    Base,
    TimestampMixin,
    doc_type_enum,
    document_status_enum,
    uuid_pk,
)


class Document(TimestampMixin, Base):
    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint("content_hash", name="uq_documents_content_hash"),
        CheckConstraint("version >= 1", name="ck_documents_version"),
        CheckConstraint(
            "supersedes_document_id IS DISTINCT FROM id",
            name="ck_documents_no_self_supersede",
        ),
        Index("ix_documents_published_at", text("published_at DESC")),
        Index("ix_documents_doc_type_published_at", "doc_type", text("published_at DESC")),
        Index(
            "ix_documents_competitor_id_published_at",
            "competitor_id",
            text("published_at DESC"),
        ),
        Index(
            "ix_documents_status",
            "status",
            postgresql_where=text("status IN ('pending','failed')"),
        ),
        Index(
            "ix_documents_metadata",
            "metadata",
            postgresql_using="gin",
            postgresql_ops={"metadata": "jsonb_path_ops"},
        ),
        Index(
            "ix_documents_supersedes_document_id",
            "supersedes_document_id",
            postgresql_where=text("supersedes_document_id IS NOT NULL"),
        ),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    source_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("sources.id", ondelete="RESTRICT"), nullable=False
    )
    competitor_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("competitors.id", ondelete="SET NULL"), nullable=True
    )
    doc_type: Mapped[str] = mapped_column(doc_type_enum, nullable=False)
    title: Mapped[str] = mapped_column(nullable=False)
    url: Mapped[str | None] = mapped_column(nullable=True)
    published_at: Mapped[datetime] = mapped_column(nullable=False)
    raw_text: Mapped[str] = mapped_column(nullable=False)
    summary: Mapped[str | None] = mapped_column(nullable=True)
    language: Mapped[str] = mapped_column(
        String(8), nullable=False, server_default=text("'en'")
    )
    content_hash: Mapped[str] = mapped_column(CHAR(64), nullable=False)
    version: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("1")
    )
    supersedes_document_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("documents.id"), nullable=True
    )
    status: Mapped[str] = mapped_column(
        document_status_enum, nullable=False, server_default=text("'pending'")
    )
    error_detail: Mapped[str | None] = mapped_column(nullable=True)
    is_synthetic: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false")
    )
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, server_default=text("'{}'")
    )
