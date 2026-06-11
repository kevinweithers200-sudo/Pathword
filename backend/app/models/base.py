"""Declarative base, naming convention, timestamp mixin, and Postgres enum types.

Mirrors Section 5 (Database Design) of the plan letter-for-letter:
- Every PK is ``id uuid PRIMARY KEY DEFAULT gen_random_uuid()``.
- Every table carries ``created_at``/``updated_at timestamptz NOT NULL DEFAULT now()``.
- The naming convention dict reproduces the index/constraint names from 5.4 / 5.8.

The enum *types* are created by migration ``0001_extensions_and_enums``; the
``PGEnum`` definitions here use ``create_type=False`` so SQLAlchemy never tries to
emit ``CREATE TYPE`` during model-driven DDL or autogenerate.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import MetaData, Text, text
from sqlalchemy.dialects.postgresql import ENUM as PGEnum
from sqlalchemy.dialects.postgresql import TIMESTAMP
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# Section 5.8 — naming convention so autogenerate emits the names used in 5.4.
# PK/FK names are intentionally absent: the 0002 hand-written DDL lets Postgres
# assign its default ``<table>_pkey`` / ``<table>_<col>_fkey`` names, and adding
# the "pk"/"fk" keys here would cause autogenerate to see spurious renames on
# every existing table.  uq/ix/ck names are spelled out explicitly in the DDL
# and match the patterns below.
NAMING_CONVENTION = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
}


class Base(DeclarativeBase):
    """Shared declarative base carrying the 5.4/5.8 naming convention.

    ``type_annotation_map`` pins the Python-type defaults to the exact Postgres
    types used in the 5.3 DDL so ``alembic check`` sees no spurious type diffs:
    bare ``str`` -> ``text`` (not varchar) and bare ``datetime`` ->
    ``timestamptz`` (not naive timestamp).
    """

    metadata = MetaData(naming_convention=NAMING_CONVENTION)

    type_annotation_map = {
        str: Text(),
        datetime: TIMESTAMP(timezone=True),
    }


class TimestampMixin:
    """``created_at``/``updated_at`` columns per 5.1.

    ``updated_at`` is solely owned by the per-table ``set_updated_at`` trigger
    installed in migration 0002; do not rely on ORM-level ``onupdate`` to keep
    it current.
    """

    created_at: Mapped[datetime] = mapped_column(
        server_default=text("now()"),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        server_default=text("now()"),
        nullable=False,
    )


def uuid_pk() -> Mapped[uuid.UUID]:
    """Standard primary key column: ``uuid PRIMARY KEY DEFAULT gen_random_uuid()``."""
    return mapped_column(
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )


# ---------------------------------------------------------------------------
# Postgres enum types (Section 5.2). create_type=False: types are owned by
# migration 0001; models reference them by name only.
# ---------------------------------------------------------------------------


def _enum(name: str, *values: str) -> PGEnum:
    return PGEnum(*values, name=name, create_type=False)


doc_type_enum = _enum(
    "doc_type",
    "press_release",
    "news_article",
    "regulatory_announcement",
    "earnings_call",
    "product_launch",
)
document_status_enum = _enum(
    "document_status",
    "pending",
    "processing",
    "processed",
    "failed",
)
event_type_enum = _enum(
    "event_type",
    "product_launch",
    "acquisition",
    "partnership",
    "charter_approval",
    "ai_announcement",
    "funding",
    "regulatory_action",
    "executive_change",
    "market_entry",
)
user_role_enum = _enum(
    "user_role",
    "admin",
    "analyst",
    "product_manager",
    "executive",
)
alert_status_enum = _enum(
    "alert_status",
    "open",
    "acknowledged",
    "resolved",
)
severity_level_enum = _enum(
    "severity_level",
    "low",
    "medium",
    "high",
    "critical",
)
trend_status_enum = _enum(
    "trend_status",
    "emerging",
    "active",
    "fading",
)
insight_type_enum = _enum(
    "insight_type",
    "impact_assessment",
    "opportunity",
    "threat",
    "recommendation",
)
entity_type_enum = _enum(
    "entity_type",
    "company",
    "person",
    "product",
    "technology",
    "regulator",
    "financial_metric",
    "location",
)
source_type_enum = _enum(
    "source_type",
    "mock",
    "rss",
    "web_scrape",
    "api",
)
run_status_enum = _enum(
    "run_status",
    "running",
    "completed",
    "failed",
)
chat_role_enum = _enum(
    "chat_role",
    "user",
    "assistant",
    "system",
)
