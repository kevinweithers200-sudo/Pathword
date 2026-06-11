"""``alert_rules`` table (Section 5.3, Intelligence)."""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import Boolean, ForeignKey, UniqueConstraint, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, TimestampMixin, severity_level_enum, uuid_pk


class AlertRule(TimestampMixin, Base):
    __tablename__ = "alert_rules"
    __table_args__ = (
        UniqueConstraint(
            "created_by", "name", name="uq_alert_rules_created_by_name"
        ),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    created_by: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(nullable=False)
    description: Mapped[str] = mapped_column(nullable=False, server_default=text("''"))
    condition: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    min_severity: Mapped[str] = mapped_column(
        severity_level_enum, nullable=False, server_default=text("'low'")
    )
    is_enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("true")
    )
