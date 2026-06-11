"""Idempotent seed script for Pathword (§5.9 Seed Data Plan).

Seeds:
  - 4 demo users  (admin / analyst / product_manager / executive)
  - 10 competitors
  - 1 mock source row

Usage (from repo root, with DATABASE_URL pointing at your local Postgres):
    $env:DATABASE_URL='postgresql+asyncpg://pathword:pathword@127.0.0.1:5432/pathword'
    uv --project backend run python scripts/seed.py

Or inside the backend container (DATABASE_URL is already set via Compose):
    python -m scripts.seed

Idempotent via ``ON CONFLICT DO UPDATE`` on natural keys:
  users.email / competitors.slug / sources.name

DATABASE_URL resolution order:
  1. ``DATABASE_URL`` environment variable (always wins).
  2. Settings fallback loaded from the repo-root ``.env`` file.
     If that yields a URL whose host is ``postgres`` (the in-container
     hostname) and the script is not running inside a container, the
     script exits with an actionable error rather than hanging on a
     connection attempt.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from urllib.parse import urlparse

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
    {
        "name": "Cross River",
        "slug": "cross-river",
        "aliases": ["Cross River Bank"],
        "is_tracked": True,
    },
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
# Container detection helpers
# ---------------------------------------------------------------------------


def _running_in_container() -> bool:
    """Return True when the process appears to be inside a Docker container."""
    if Path("/.dockerenv").exists():
        return True
    if os.environ.get("PATHWORD_IN_CONTAINER"):
        return True
    return False


def _is_container_hostname(url: str) -> bool:
    """Return True when *url* has hostname ``postgres`` (the Compose service name)."""
    try:
        return urlparse(url).hostname == "postgres"
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


async def main() -> None:
    # Resolve DATABASE_URL: env var takes priority, then Settings.
    database_url = os.environ.get("DATABASE_URL") or get_settings().database_url
    if not database_url:
        print(
            "ERROR: DATABASE_URL is not set.\n"
            "Set it before running this script, e.g.:\n\n"
            "  $env:DATABASE_URL='postgresql+asyncpg://pathword:pathword@127.0.0.1:5432/pathword'\n\n"
            "Or use `docker compose exec backend python -m scripts.seed` once the "
            "backend container is running.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Guard: Settings fallback may yield the in-container hostname ``postgres``.
    # Connecting to that from a dev machine will hang; tell the user what to do.
    if _is_container_hostname(database_url) and not _running_in_container():
        print(
            "ERROR: DATABASE_URL resolves to host 'postgres' (the Docker Compose\n"
            "internal hostname), but this script is not running inside a container.\n\n"
            "Export the host-accessible URL first:\n\n"
            "  $env:DATABASE_URL='postgresql+asyncpg://pathword:pathword@127.0.0.1:5432/pathword'\n\n"
            "Or use `docker compose exec backend python -m scripts.seed` once the "
            "backend container is running.",
            file=sys.stderr,
        )
        sys.exit(1)

    engine = create_async_engine(database_url, pool_size=1, max_overflow=0)

    try:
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

            stmt_users = pg_insert(User).values(user_rows)
            stmt_users = stmt_users.on_conflict_do_update(
                index_elements=["email"],
                set_={
                    "full_name": stmt_users.excluded.full_name,
                    "role": stmt_users.excluded.role,
                    "password_hash": stmt_users.excluded.password_hash,
                },
            )
            await conn.execute(stmt_users)

            # --- Competitors --------------------------------------------------
            stmt_competitors = pg_insert(Competitor).values(_COMPETITORS)
            stmt_competitors = stmt_competitors.on_conflict_do_update(
                index_elements=["slug"],
                set_={
                    "name": stmt_competitors.excluded.name,
                    "aliases": stmt_competitors.excluded.aliases,
                    "is_tracked": stmt_competitors.excluded.is_tracked,
                },
            )
            await conn.execute(stmt_competitors)

            # --- Sources ------------------------------------------------------
            stmt_sources = pg_insert(Source).values(_SOURCES)
            stmt_sources = stmt_sources.on_conflict_do_update(
                index_elements=["name"],
                set_={
                    "source_type": stmt_sources.excluded.source_type,
                    "source_key": stmt_sources.excluded.source_key,
                    "config": stmt_sources.excluded.config,
                },
            )
            await conn.execute(stmt_sources)

    finally:
        await engine.dispose()

    n_sources = len(_SOURCES)
    source_word = "source" if n_sources == 1 else "sources"
    print(
        f"Seeded: {len(_USERS)} users, {len(_COMPETITORS)} competitors, "
        f"{n_sources} {source_word}"
    )


if __name__ == "__main__":
    asyncio.run(main())
