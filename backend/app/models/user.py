"""``users`` table (Section 5.3, Identity and reference tables)."""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import Boolean, UniqueConstraint, text
from sqlalchemy.dialects.postgresql import CITEXT
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, TimestampMixin, user_role_enum, uuid_pk


class User(TimestampMixin, Base):
    __tablename__ = "users"
    __table_args__ = (UniqueConstraint("email", name="uq_users_email"),)

    id: Mapped[uuid.UUID] = uuid_pk()
    email: Mapped[str] = mapped_column(CITEXT, nullable=False)
    password_hash: Mapped[str] = mapped_column(nullable=False)  # bcrypt, cost 12
    full_name: Mapped[str] = mapped_column(nullable=False)
    role: Mapped[str] = mapped_column(
        user_role_enum, nullable=False, server_default=text("'analyst'")
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("true")
    )
    last_login_at: Mapped[datetime | None] = mapped_column(nullable=True)
