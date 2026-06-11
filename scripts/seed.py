"""Idempotent seed script for Pathword (§5.9 Seed Data Plan).

Seeds:
  - 4 demo users  (admin / analyst / product_manager / executive)
  - 10 competitors
  - 1 mock source row

Usage (from repo root):
    uv --project backend run python scripts/seed.py

Or inside the container:
    python -m scripts.seed

Idempotent via ``ON CONFLICT DO UPDATE`` on natural keys:
  users.email / competitors.slug / sources.name
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

# Make the backend package importable when running from the repo root.
_BACKEND = Path(__file__).resolve().parents[1] / "backend"
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from sqlalchemy.dialects.postgresql import insert as pg_insert  # noqa: E402
from sqlalchemy.ext.asyncio import create_async_engine  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.core.security import hash_password  # noqa: E402
from app.models.competitor import Competitor  # noqa: E402
from app.models.source import Source  # noqa: E402
from app.models.user import User  # noqa: E402

# ---------------------------------------------------------------------------
# Seed data (§5.9)
# ---------------------------------------------------------------------------

_PASSWORD = "Pathword!Demo1"

_USERS = [
    {"email": "admin@pathword.local", "full_name": "Avery Admin", "role": "admin"},
    {"email": "analyst@pathword.local", "full_name": "Dana Analyst", "role": "analyst"},
    {"email": "pm@pathword.local", "full_name": "Morgan Product", "role": "product_manager"},
    {"email": "exec@pathword.local", "full_name": "Jordan Executive", "role": "executive"},
]

_COMPETITORS = [
    {"name": "Stripe", "slug": "stripe", "aliases": [], "is_tracked": True},
    {"name": "Block", "slug": "block", "aliases": ["Square", "Block Inc."], "is_tracked": True},
    {"name": "Chime", "slug": "chime", "aliases": [], "is_tracked": True},
    {"name": "SoFi", "slug": "sofi", "aliases": [], "is_tracked": True},
    {"name": "Marqeta", "slug": "marqeta", "aliases": [], "is_tracked": True},
    {"name": "Plaid", "slug": "plaid", "aliases": [], "is_tracked": True},
    {"name": "Adyen", "slug": "adyen", "aliases": [], "is_tracked": True},
    {"name": "Nubank", "slug": "nubank", "aliases": ["Nu Holdings"], "is_tracked": True},
    {"name": "Green Dot", "slug": "green-dot", "aliases": [], "is_tracked": True},
    {"name": "Cross River", "slug": "cross-river", "aliases": ["Cross River Bank"], "is_tracked": True},
]

_SOURCES = [
    {
        "name": "Mock Fixture Feed",
        "source_type": "mock",
        "source_key": "mock",
        "config": {"fixture_path": "data/mock/"},
    },
]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


async def main() -> None:
    # Resolve DATABASE_URL: env var takes priority, then Settings.
    database_url = os.environ.get("DATABASE_URL") or get_settings().database_url
    if not database_url:
        raise RuntimeError(
            "DATABASE_URL is not set. "
            "Export it or add it to backend/.env before running this script."
        )

    engine = create_async_engine(database_url, pool_size=1, max_overflow=0)

    async with engine.begin() as conn:
        # --- Users --------------------------------------------------------
        # Hash passwords per-user (separate salt per bcrypt convention).
        user_rows = [
            {
                "email": u["email"],
                "full_name": u["full_name"],
                "role": u["role"],
                "password_hash": hash_password(_PASSWORD),
                "is_active": True,
            }
            for u in _USERS
        ]

        stmt_users = (
            pg_insert(User)
            .values(user_rows)
            .on_conflict_do_update(
                index_elements=["email"],
                set_={
                    "full_name": pg_insert(User).excluded.full_name,
                    "role": pg_insert(User).excluded.role,
                    "password_hash": pg_insert(User).excluded.password_hash,
                },
            )
        )
        await conn.execute(stmt_users)

        # --- Competitors --------------------------------------------------
        stmt_competitors = (
            pg_insert(Competitor)
            .values(_COMPETITORS)
            .on_conflict_do_update(
                index_elements=["slug"],
                set_={
                    "name": pg_insert(Competitor).excluded.name,
                    "aliases": pg_insert(Competitor).excluded.aliases,
                    "is_tracked": pg_insert(Competitor).excluded.is_tracked,
                },
            )
        )
        await conn.execute(stmt_competitors)

        # --- Sources ------------------------------------------------------
        stmt_sources = (
            pg_insert(Source)
            .values(_SOURCES)
            .on_conflict_do_update(
                index_elements=["name"],
                set_={
                    "source_type": pg_insert(Source).excluded.source_type,
                    "source_key": pg_insert(Source).excluded.source_key,
                    "config": pg_insert(Source).excluded.config,
                },
            )
        )
        await conn.execute(stmt_sources)

    await engine.dispose()

    print(f"Seeded: {len(_USERS)} users, {len(_COMPETITORS)} competitors, {len(_SOURCES)} source")


if __name__ == "__main__":
    asyncio.run(main())
