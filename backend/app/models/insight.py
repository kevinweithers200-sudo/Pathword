"""``insights`` table (Section 5.3, Intelligence)."""

from __future__ import annotations

import uuid
from decimal import Decimal
from typing import Any

from sqlalchemy import CheckConstraint, ForeignKey, Index, Numeric, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import (
    Base,
    TimestampMixin,
    insight_type_enum,
    severity_level_enum,
    uuid_pk,
)


class Insight(TimestampMixin, Base):
    __tablename__ = "insights"
    __table_args__ = (
        CheckConstraint(
            "confidence >= 0 AND confidence <= 1", name="ck_insights_confidence"
        ),
        Index(
            "ix_insights_insight_type_created_at",
            "insight_type",
            text("created_at DESC"),
        ),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    insight_type: Mapped[str] = mapped_column(insight_type_enum, nullable=False)
    title: Mapped[str] = mapped_column(nullable=False)
    body_markdown: Mapped[str] = mapped_column(nullable=False)
    impact_level: Mapped[str] = mapped_column(severity_level_enum, nullable=False)
    confidence: Mapped[Decimal] = mapped_column(Numeric(4, 3), nullable=False)
    competitor_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("competitors.id", ondelete="SET NULL"), nullable=True
    )
    event_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("events.id", ondelete="SET NULL"), nullable=True
    )
    trend_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("trends.id", ondelete="SET NULL"), nullable=True
    )
    payload: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'")
    )
    created_by_agent: Mapped[str] = mapped_column(
        nullable=False, server_default=text("'intelligence_agent'")
    )
