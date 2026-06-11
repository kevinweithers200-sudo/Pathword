"""``sources`` table (Section 5.3, Identity and reference tables)."""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import Boolean, UniqueConstraint, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, TimestampMixin, source_type_enum, uuid_pk


class Source(TimestampMixin, Base):
    __tablename__ = "sources"
    __table_args__ = (UniqueConstraint("name", name="uq_sources_name"),)

    id: Mapped[uuid.UUID] = uuid_pk()
    name: Mapped[str] = mapped_column(nullable=False)
    source_type: Mapped[str] = mapped_column(
        source_type_enum, nullable=False, server_default=text("'mock'")
    )
    source_key: Mapped[str] = mapped_column(
        nullable=False, server_default=text("'mock'")
    )
    base_url: Mapped[str | None] = mapped_column(nullable=True)
    config: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'")
    )
    is_enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("true")
    )
