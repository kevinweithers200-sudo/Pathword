"""Async Alembic environment for Pathword (Section 5.8).

- Resolves the DB URL from ``DATABASE_URL`` (env var) falling back to
  ``Settings.database_url``.
- ``target_metadata = Base.metadata`` (all 21 tables, imported via
  ``app.models``).
- ``include_object`` excludes the LangGraph Postgres checkpointer tables, which
  the checkpointer owns and creates via its own ``setup()`` call.
- ``compare_server_default=False`` to avoid trigger/default diff noise so
  ``alembic check`` stays clean against the hand-written revisions.
"""

from __future__ import annotations

import asyncio
import os
from logging.config import fileConfig
from typing import Any

from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

from alembic import context

# Register every model on Base.metadata.
from app.core.config import get_settings
from app.models import Base

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata

# Tables owned by the LangGraph Postgres checkpointer (5.3 / 5.8) — never
# autogenerate against these. ``checkpoint_migrations`` is created by newer
# checkpointer versions; excluded as well per the task spec.
_CHECKPOINTER_TABLES = {
    "checkpoints",
    "checkpoint_blobs",
    "checkpoint_writes",
    "checkpoint_migrations",
}


def _database_url() -> str:
    url = os.getenv("DATABASE_URL") or get_settings().database_url
    if not url:
        raise RuntimeError(
            "No database URL: set DATABASE_URL or Settings.database_url"
        )
    return url


def include_object(
    obj: Any,
    name: str | None,
    type_: str,
    reflected: bool,
    compare_to: Any,
) -> bool:
    """Exclude LangGraph checkpointer tables from autogenerate/check."""
    if type_ == "table" and name in _CHECKPOINTER_TABLES:
        return False
    return True


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode (emit SQL to stdout)."""
    context.configure(
        url=_database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        include_object=include_object,
        compare_server_default=False,
    )
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        include_object=include_object,
        compare_server_default=False,
    )
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """Create an async engine and run migrations against it."""
    configuration = config.get_section(config.config_ini_section) or {}
    configuration["sqlalchemy.url"] = _database_url()
    connectable = async_engine_from_config(
        configuration,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)

    await connectable.dispose()


def run_migrations_online() -> None:
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
