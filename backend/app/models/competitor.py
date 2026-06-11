"""``competitors`` table (Section 5.3, Identity and reference tables)."""

from __future__ import annotations

import uuid

from sqlalchemy import ARRAY, Boolean, Text, UniqueConstraint, text
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, TimestampMixin, uuid_pk


class Competitor(TimestampMixin, Base):
    __tablename__ = "competitors"
    __table_args__ = (
        UniqueConstraint("name", name="uq_competitors_name"),
        UniqueConstraint("slug", name="uq_competitors_slug"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    name: Mapped[str] = mapped_column(nullable=False)
    slug: Mapped[str] = mapped_column(nullable=False)  # url-safe, e.g. 'cross-river'
    website_url: Mapped[str | None] = mapped_column(nullable=True)
    description: Mapped[str] = mapped_column(nullable=False, server_default=text("''"))
    ticker: Mapped[str | None] = mapped_column(nullable=True)  # NULL for private companies
    aliases: Mapped[list[str]] = mapped_column(
        ARRAY(Text()), nullable=False, server_default=text("'{}'")
    )
    is_tracked: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("true")
    )
