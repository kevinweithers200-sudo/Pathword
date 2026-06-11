"""``extracted_entities`` table (Section 5.3, Document pipeline tables)."""

from __future__ import annotations

import uuid
from decimal import Decimal

from sqlalchemy import (
    CheckConstraint,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, TimestampMixin, entity_type_enum, uuid_pk


class ExtractedEntity(TimestampMixin, Base):
    __tablename__ = "extracted_entities"
    __table_args__ = (
        UniqueConstraint(
            "document_id",
            "entity_type",
            "normalized_name",
            name="uq_extracted_entities_doc_type_name",
        ),
        CheckConstraint(
            "confidence >= 0 AND confidence <= 1",
            name="ck_extracted_entities_confidence",
        ),
        Index("ix_extracted_entities_normalized_name", "normalized_name"),
        Index("ix_extracted_entities_competitor_id", "competitor_id"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    entity_type: Mapped[str] = mapped_column(entity_type_enum, nullable=False)
    name: Mapped[str] = mapped_column(nullable=False)  # surface form as extracted
    normalized_name: Mapped[str] = mapped_column(nullable=False)  # lowercased canonical
    competitor_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("competitors.id", ondelete="SET NULL"), nullable=True
    )
    confidence: Mapped[Decimal] = mapped_column(Numeric(4, 3), nullable=False)
    mention_count: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("1")
    )
