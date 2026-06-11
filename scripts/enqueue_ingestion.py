"""Fire-and-forget mock-ingestion enqueuer — the ``just ingest`` target (§3.6).

This is the THIN in-container entry the ``just ingest`` recipe runs::

    docker compose exec worker uv run python -m scripts.enqueue_ingestion

It resolves the seeded ``Mock Fixture Feed`` source (``source_key='mock'``),
creates an ARQ pool from ``REDIS_URL``, and enqueues ONE
``run_source_ingestion(source_id)`` job — then exits. It does NOT tail progress
(the worker does the work asynchronously; tail it with `just logs worker` or use
``scripts/ingest_mock.py`` for a polling client). It deliberately mirrors only
the enqueue half of the admin endpoint (§7.8.1): it does NOT create the
``ingestion_runs`` row up front, so the worker's ``run_source_ingestion`` takes
its create-if-absent path (``run_id=None``) and creates the run itself. The
admin-API path (``scripts/ingest_mock.py`` / the demo curl) is the one that
pre-creates the row to enforce the 409 active-run guard; this thin recipe is the
direct queue poke for local/dev convenience.

Unlike the admin trigger, this does NOT pass an explicit ``since``/``limit``: the
worker uses its incremental watermark. On a first run (no prior completed run for
the source) that means a full backfill; after a completed run it means
incremental. For a deterministic FULL-corpus ingest regardless of prior runs, use
``scripts/ingest_mock.py`` (which passes a backfill ``since``).

DATABASE_URL / REDIS_URL resolution mirrors ``scripts/seed.py``: the env vars
(set by Compose inside the container) win; the host-vs-container ``postgres``
hostname guard tells a dev who runs this OUTSIDE a container what to do.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from urllib.parse import urlparse

# Make the backend package importable when running from the repo root.
# (Same pattern as scripts/seed.py)
_BACKEND = Path(__file__).resolve().parents[1] / "backend"
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from arq import create_pool  # noqa: E402
from arq.connections import RedisSettings  # noqa: E402
from sqlalchemy import select  # noqa: E402
from sqlalchemy.ext.asyncio import create_async_engine  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.models.source import Source  # noqa: E402

_MOCK_SOURCE_KEY = "mock"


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


async def _resolve_mock_source_id(database_url: str) -> str:
    """Return the id of the seeded Mock Fixture Feed source, or exit with guidance."""
    engine = create_async_engine(database_url, pool_size=1, max_overflow=0)
    try:
        async with engine.connect() as conn:
            source_id = await conn.scalar(
                select(Source.id).where(Source.source_key == _MOCK_SOURCE_KEY)
            )
    finally:
        await engine.dispose()

    if source_id is None:
        print(
            f"ERROR: no source with source_key={_MOCK_SOURCE_KEY!r} found. "
            "Run `just seed` (scripts/seed.py) first.",
            file=sys.stderr,
        )
        sys.exit(1)
    return str(source_id)


async def main() -> None:
    settings = get_settings()
    database_url = os.environ.get("DATABASE_URL") or settings.database_url
    redis_url = os.environ.get("REDIS_URL") or settings.redis_url

    if not database_url:
        print(
            "ERROR: DATABASE_URL is not set. Run inside the worker/backend container "
            "(`just ingest`) where Compose provides it, or export it for a host run.",
            file=sys.stderr,
        )
        sys.exit(1)
    if not redis_url:
        print(
            "ERROR: REDIS_URL is not set. Run inside the worker/backend container "
            "(`just ingest`) where Compose provides it, or export it for a host run.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Guard: the Settings fallback may yield the in-container ``postgres`` hostname;
    # connecting to that from a dev machine hangs. Tell the user what to do.
    if _is_container_hostname(database_url) and not _running_in_container():
        print(
            "ERROR: DATABASE_URL resolves to host 'postgres' (the Compose internal\n"
            "hostname) but this is not running inside a container. Use\n"
            "`just ingest` (runs inside the worker container), or export a\n"
            "host-accessible DATABASE_URL/REDIS_URL.",
            file=sys.stderr,
        )
        sys.exit(1)

    source_id = await _resolve_mock_source_id(database_url)

    pool = await create_pool(RedisSettings.from_dsn(redis_url))
    try:
        job = await pool.enqueue_job("run_source_ingestion", source_id)
    finally:
        await pool.aclose()

    job_id = job.job_id if job is not None else "<already-queued>"
    print(f"Enqueued run_source_ingestion(source_id={source_id}) — job {job_id}")


if __name__ == "__main__":
    asyncio.run(main())
