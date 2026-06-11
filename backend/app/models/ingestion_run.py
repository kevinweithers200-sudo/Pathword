"""``ingestion_runs`` table (Section 5.3, Operations)."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import ForeignKey, Index, Integer, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, TimestampMixin, run_status_enum, uuid_pk


class IngestionRun(TimestampMixin, Base):
    __tablename__ = "ingestion_runs"
    __table_args__ = (
        Index(
            "ix_ingestion_runs_source_id_started_at",
            "source_id",
            text("started_at DESC"),
        ),
        # §7.8.1 active-run guard: at most one ``running`` run per source. The admin
        # trigger endpoint relies on this partial unique index to make its
        # SELECT-then-INSERT race-safe (a concurrent second trigger trips the
        # constraint and is converted to 409 DUPLICATE_RESOURCE). Created by
        # migration 0005. Terminal rows (completed/failed) are unconstrained.
        Index(
            "uq_ingestion_runs_one_running_per_source",
            "source_id",
            unique=True,
            postgresql_where=text("status = 'running'"),
        ),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    source_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("sources.id", ondelete="CASCADE"), nullable=False
    )
    status: Mapped[str] = mapped_column(
        run_status_enum, nullable=False, server_default=text("'running'")
    )
    started_at: Mapped[datetime] = mapped_column(nullable=False, server_default=text("now()"))
    finished_at: Mapped[datetime | None] = mapped_column(nullable=True)
    docs_discovered: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    docs_ingested: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    docs_failed: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    error_detail: Mapped[str | None] = mapped_column(nullable=True)
    stats: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'")
    )
