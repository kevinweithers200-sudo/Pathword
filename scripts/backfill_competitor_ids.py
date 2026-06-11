"""Backfill ``documents.competitor_id`` from the authoritative mock ``competitor_name``.

**Why this exists.** Ingestion sets ``documents.competitor_id`` from the LLM
metadata-extraction node's ``metadata.competitor_name`` (``ingestion_pipeline.py``
step 5), NOT from the authoritative ``competitor_name`` the mock connector already
carries in each source document. gpt-5-mini under-populates that field: of the 150
ingested mock docs, all extracted a summary successfully, yet only 54 received a
``competitor_id`` even though 135 carry an authoritative competitor in their source
JSON. Because the ``research_agent``'s ``rewrite_query`` turns a named competitor
into a **hard pre-filter** on ``documents.competitor_id`` (§6.3.4), every
competitor-named question whose gold doc has a NULL ``competitor_id`` is wrongly
excluded at retrieval → a false refusal. That defect surfaced as failing P3.8 eval
gates (answer relevance / citation precision / refusal correctness).

**What it does.** Deterministic, idempotent corpus repair: for each ``documents``
row, look up its source mock ``competitor_name`` by ``url`` (the stable, unique key
— the ``doc-mock-NNNN`` id is the connector ``external_id`` and is not persisted),
resolve it to a ``competitors.id`` by exact case-insensitive name/alias match (the
same :func:`~app.agents.ingestion_pipeline._match_competitor` logic the pipeline
uses), and set ``competitor_id`` when it differs. Docs whose source has no
competitor (the 15 industry-wide docs) are left NULL. No LLM calls; safe to re-run.

Usage (from repo root, host-side):
    $env:DATABASE_URL='postgresql+asyncpg://pathword:pathword@127.0.0.1:5432/pathword'
    uv --project backend run python scripts/backfill_competitor_ids.py [--dry-run]

DATABASE_URL resolution mirrors ``scripts/seed.py``: the env var wins, else the
``Settings`` fallback; a resolved in-container ``postgres`` hostname while running on
the host exits with an actionable error rather than hanging.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlparse

# Make the backend package importable when running from the repo root.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_BACKEND = _REPO_ROOT / "backend"
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from sqlalchemy import select, update  # noqa: E402
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine  # noqa: E402

from app.agents.ingestion_pipeline import (  # noqa: E402
    _build_competitor_lookup,
    _match_competitor,
)
from app.core.config import get_settings  # noqa: E402
from app.models.document import Document  # noqa: E402

_MOCK_DIR = _REPO_ROOT / "data" / "mock"


def _running_in_container() -> bool:
    return Path("/.dockerenv").exists() or bool(os.environ.get("PATHWORD_IN_CONTAINER"))


def _is_container_hostname(url: str) -> bool:
    try:
        return urlparse(url).hostname == "postgres"
    except Exception:  # noqa: BLE001
        return False


def _load_source_competitor_by_url() -> dict[str, str]:
    """Map each mock document's ``url`` -> its authoritative ``competitor_name``.

    Reads every per-document JSON in ``data/mock/`` (skipping ``manifest.json`` and
    ``GROUND_TRUTH.json``). Only docs whose source carries a non-empty
    ``competitor_name`` are included; the 15 industry-wide docs are omitted so they
    stay NULL.
    """
    by_url: dict[str, str] = {}
    for path in sorted(_MOCK_DIR.glob("*.json")):
        if path.name in {"manifest.json", "GROUND_TRUTH.json"}:
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        url = doc.get("url")
        competitor = doc.get("competitor_name")
        if url and competitor:
            by_url[url] = competitor
    return by_url


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would change without writing.",
    )
    args = parser.parse_args()

    database_url = os.environ.get("DATABASE_URL") or get_settings().database_url
    if not database_url:
        print(
            "ERROR: DATABASE_URL is not set. e.g.:\n"
            "  $env:DATABASE_URL='postgresql+asyncpg://pathword:pathword@127.0.0.1:5432/pathword'",
            file=sys.stderr,
        )
        sys.exit(1)
    if _is_container_hostname(database_url) and not _running_in_container():
        print(
            "ERROR: DATABASE_URL resolves to host 'postgres' (Compose-internal) but this "
            "script is not in a container. Use 127.0.0.1:5432 from the host.",
            file=sys.stderr,
        )
        sys.exit(1)

    source_by_url = _load_source_competitor_by_url()
    if not source_by_url:
        print(f"ERROR: no source mock documents with a competitor found under {_MOCK_DIR}.")
        sys.exit(1)

    engine = create_async_engine(database_url, pool_size=1, max_overflow=0)
    sessionmaker = async_sessionmaker(engine, expire_on_commit=False)
    set_count = already_correct = unmatched = no_source = 0
    unmatched_names: set[str] = set()
    try:
        async with sessionmaker() as session:
            # Reuse the pipeline's exact name/alias resolution.
            lookup = await _build_competitor_lookup(session)

            docs = (
                await session.execute(
                    select(Document.id, Document.url, Document.competitor_id)
                )
            ).all()
            for doc_id, url, current_cid in docs:
                source_name = source_by_url.get(url or "")
                if not source_name:
                    no_source += 1
                    continue
                resolved = _match_competitor(source_name, lookup)
                if resolved is None:
                    unmatched += 1
                    unmatched_names.add(source_name)
                    continue
                if current_cid == resolved:
                    already_correct += 1
                    continue
                if not args.dry_run:
                    await session.execute(
                        update(Document)
                        .where(Document.id == doc_id)
                        .values(competitor_id=resolved)
                    )
                set_count += 1
            if not args.dry_run:
                await session.commit()
    finally:
        await engine.dispose()

    verb = "Would set" if args.dry_run else "Set"
    print(
        f"{verb} competitor_id on {set_count} docs; {already_correct} already correct; "
        f"{no_source} have no source competitor (left NULL); {unmatched} unmatched names."
    )
    if unmatched_names:
        print(f"  Unmatched competitor names (no competitors row): {sorted(unmatched_names)}")


if __name__ == "__main__":
    asyncio.run(main())
