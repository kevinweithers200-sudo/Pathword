"""``topics`` and the ``document_topics`` join table (Section 5.3)."""

from __future__ import annotations

import uuid
from decimal import Decimal

from sqlalchemy import (
    CheckConstraint,
    ForeignKey,
    Index,
    Numeric,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, TimestampMixin, uuid_pk


class Topic(TimestampMixin, Base):
    __tablename__ = "topics"
    __table_args__ = (
        UniqueConstraint("name", name="uq_topics_name"),
        UniqueConstraint("slug", name="uq_topics_slug"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    name: Mapped[str] = mapped_column(nullable=False)
    slug: Mapped[str] = mapped_column(nullable=False)
    description: Mapped[str] = mapped_column(nullable=False, server_default=text("''"))


class DocumentTopic(TimestampMixin, Base):
    __tablename__ = "document_topics"
    __table_args__ = (
        UniqueConstraint(
            "document_id", "topic_id", name="uq_document_topics_document_id_topic_id"
        ),
        CheckConstraint(
            "confidence >= 0 AND confidence <= 1",
            name="ck_document_topics_confidence",
        ),
        Index("ix_document_topics_topic_id", "topic_id"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    topic_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("topics.id", ondelete="CASCADE"), nullable=False
    )
    confidence: Mapped[Decimal] = mapped_column(Numeric(4, 3), nullable=False)
