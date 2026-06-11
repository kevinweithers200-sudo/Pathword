"""``trends`` and the ``trend_documents`` join table (Section 5.3, Intelligence)."""

from __future__ import annotations

import uuid
from datetime import date, datetime
from decimal import Decimal

from sqlalchemy import (
    CheckConstraint,
    Date,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, TimestampMixin, trend_status_enum, uuid_pk


class Trend(TimestampMixin, Base):
    __tablename__ = "trends"
    __table_args__ = (
        CheckConstraint(
            "topic_id IS NOT NULL OR competitor_id IS NOT NULL",
            name="ck_trends_signal",
        ),
        CheckConstraint("window_end >= window_start", name="ck_trends_window"),
        Index(
            "ix_trends_status_last_evaluated_at",
            "status",
            text("last_evaluated_at DESC"),
        ),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    topic_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("topics.id", ondelete="SET NULL"), nullable=True
    )
    competitor_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("competitors.id", ondelete="SET NULL"), nullable=True
    )
    title: Mapped[str] = mapped_column(nullable=False)
    description: Mapped[str] = mapped_column(nullable=False, server_default=text("''"))
    status: Mapped[str] = mapped_column(
        trend_status_enum, nullable=False, server_default=text("'emerging'")
    )
    z_score: Mapped[Decimal] = mapped_column(Numeric(8, 4), nullable=False)
    doc_count: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("0")
    )
    window_start: Mapped[date] = mapped_column(Date, nullable=False)
    window_end: Mapped[date] = mapped_column(Date, nullable=False)
    first_detected_at: Mapped[datetime] = mapped_column(
        nullable=False, server_default=text("now()")
    )
    last_evaluated_at: Mapped[datetime] = mapped_column(
        nullable=False, server_default=text("now()")
    )


class TrendDocument(TimestampMixin, Base):
    __tablename__ = "trend_documents"
    __table_args__ = (
        UniqueConstraint(
            "trend_id",
            "document_id",
            name="uq_trend_documents_trend_id_document_id",
        ),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    trend_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("trends.id", ondelete="CASCADE"), nullable=False
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    weight: Mapped[Decimal] = mapped_column(
        Numeric(6, 4), nullable=False, server_default=text("1.0")
    )
