"""``briefings`` table (Section 5.3, Intelligence)."""

from __future__ import annotations

import uuid
from datetime import date
from typing import Any

from sqlalchemy import CheckConstraint, Date, UniqueConstraint, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, TimestampMixin, user_role_enum, uuid_pk


class Briefing(TimestampMixin, Base):
    __tablename__ = "briefings"
    __table_args__ = (
        UniqueConstraint(
            "briefing_date", "persona", name="uq_briefings_briefing_date_persona"
        ),
        CheckConstraint(
            "persona = ANY (ARRAY['analyst','product_manager','executive']::user_role[])",
            name="ck_briefings_persona",
        ),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    briefing_date: Mapped[date] = mapped_column(Date, nullable=False)
    persona: Mapped[str] = mapped_column(user_role_enum, nullable=False)
    title: Mapped[str] = mapped_column(nullable=False)
    body_markdown: Mapped[str] = mapped_column(nullable=False)
    stats: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'")
    )
    trace_id: Mapped[uuid.UUID | None] = mapped_column(nullable=True)
