"""Pathword mock-document ingest script (P2.2 / P2.9).

Usage
-----
Validate only (no DB writes, no OpenAI):
    uv run python scripts/ingest_mock.py --validate-only

Full ingest (P2.9 — drives the real pipeline through the admin API):
    uv run python scripts/ingest_mock.py

Re-chunk + re-embed the live corpus (P3.1 — chunk-only migration, no re-extract):
    $env:DATABASE_URL='postgresql+asyncpg://pathword:pathword@127.0.0.1:5432/pathword'
    uv --project backend run python scripts/ingest_mock.py --reingest

Re-ingest mode (``--reingest``, P3.1)
-------------------------------------
Re-runs ONLY the chunk + embed slice of the pipeline over every
``status='processed'`` document, replacing its ``document_chunks`` with the output
of the (now per-``doc_type``, §6.1.3) chunker and re-embedding via the configured
provider. It does NOT re-run the four extraction calls and NEVER touches
``extracted_entities`` / ``document_topics`` / ``events`` / ``documents.summary``
/ ``documents.status`` — extraction is preserved exactly (changing the chunker
cannot change document-level extraction, which reads the document text, not
chunks). Idempotent: ``persist_chunks`` is delete-existing-then-insert per
document, so re-running yields N rows, not 2N. Embedding-only cost (~$0.05 for the
150-doc corpus, §6.2.4). It runs against the DB named by ``DATABASE_URL`` (host
run) — NOT the admin API — and exits 0 iff every processed document re-chunked.

Full ingest mode triggers ONE ingestion run for the seeded ``Mock Fixture Feed``
source via the admin API (the same §7.8.1 path the demo curl uses), then TAILS
the run's status (``GET /admin/ingestion/runs/{id}``) until it reaches a terminal
state, printing progress as documents move through the LangGraph pipeline. It
ends with the canonical line::

    Run complete: {processed} processed, {failed} failed

and exits 0 iff ``processed == 150`` and ``failed == 0``.

Watermark note (P2.9)
---------------------
The worker computes an incremental ``since`` watermark from the most recent
COMPLETED run for the source. P2.7/P2.8 smoke runs leave completed (zero-doc)
rows whose ``finished_at`` is *after* the whole mock corpus's ``published_at``
window (2025-12-10 → 2026-06-10), so a DEFAULT trigger would discover zero new
documents. To make the full-corpus ingest deterministic regardless of prior
runs, the trigger passes an explicit ``since`` floor BEFORE the corpus window
(plus ``limit=150``), forcing a full backfill. Re-ingest stays idempotent: the
worker dedupes on ``documents.content_hash``, so already-processed docs are
skipped (counted in ``stats.skipped_duplicates``) rather than reprocessed.

Options
-------
--validate-only       Check every mock record against the Pydantic schema and the
                      manifest checksums. No DB writes or OpenAI calls. Exits 0 on
                      success, nonzero on any failure. (P2.2 behaviour, unchanged.)
--validate-first      Run validation BEFORE triggering the ingest (full-ingest
                      path only). Aborts the run if validation fails.
--mock-dir PATH       Directory containing mock JSON files (validation only).
                      Default: data/mock
--api-base URL        Admin API base. Default: http://localhost:8000/api/v1
                      (in-container use http://backend:8000/api/v1).
--poll-interval SECS  Seconds between status polls. Default: 5.0
--deadline SECS       Overall wall-clock budget before giving up and printing the
                      stuck state. Default: 1800 (30 min; NFR-4 targets ≤20 min).
--expected-count N    Number of docs expected processed for a clean exit.
                      Default: 150.

Running inside the backend/worker container:
    python -m scripts.ingest_mock --api-base http://backend:8000/api/v1
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

import httpx

# ---------------------------------------------------------------------------
# Make the backend package importable when running from the repo root.
# (Same pattern as scripts/seed.py)
# ---------------------------------------------------------------------------
_BACKEND = Path(__file__).resolve().parents[1] / "backend"
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from app.models.document import Document as _Document  # noqa: E402
from app.schemas.mock_document import MockDocument  # noqa: E402

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_EXCLUDE = frozenset({"manifest.json", "GROUND_TRUTH.json"})

# Demo admin credentials (seeded by scripts/seed.py — §5.9).
_ADMIN_EMAIL = "admin@pathword.local"
_ADMIN_PASSWORD = "Pathword!Demo1"  # noqa: S105 — demo seed credential, not a secret

# Default admin API base (host run). In-container pass http://backend:8000/api/v1.
_DEFAULT_API_BASE = "http://localhost:8000/api/v1"

# The full mock corpus size (press_release=50, news_article=40,
# regulatory_announcement=20, earnings_call=15, product_launch=25).
_EXPECTED_COUNT = 150

# A ``since`` floor strictly BEFORE the mock corpus window start (2025-12-10).
# Passing this on the trigger forces a full backfill regardless of any prior
# completed run's watermark (see the module docstring's "Watermark note").
_FULL_BACKFILL_SINCE = "2025-01-01T00:00:00Z"

# Run statuses the worker considers terminal (§7.8.2: running → completed|failed;
# ``completed`` is terminal even when docs_failed > 0).
_TERMINAL_STATUSES = frozenset({"completed", "failed"})

# HTTP timeouts: login/trigger are quick; polling is a short GET. Keep them snug
# so a hung backend surfaces fast rather than blocking the poll loop.
_HTTP_TIMEOUT = httpx.Timeout(30.0)


# ---------------------------------------------------------------------------
# Validation mode (P2.2 — unchanged)
# ---------------------------------------------------------------------------


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _validate_mode(mock_dir: Path) -> None:
    """Run full validation and print result.  Exits nonzero on any failure."""
    failures: list[str] = []

    # ------------------------------------------------------------------
    # 1. Load manifest
    # ------------------------------------------------------------------
    manifest_path = mock_dir / "manifest.json"
    if not manifest_path.exists():
        print(f"ERROR: manifest not found at {manifest_path}", file=sys.stderr)
        sys.exit(1)

    manifest = json.loads(manifest_path.read_bytes())
    manifest_files: list[dict[str, str]] = manifest.get("files", [])

    manifest_checksums: dict[str, str] = {
        entry["filename"]: entry["sha256"] for entry in manifest_files
    }
    manifest_filenames: set[str] = set(manifest_checksums.keys())

    # ------------------------------------------------------------------
    # 2. Collect doc files on disk
    # ------------------------------------------------------------------
    disk_filenames: set[str] = {p.name for p in mock_dir.glob("*.json") if p.name not in _EXCLUDE}

    # ------------------------------------------------------------------
    # 3. Cross-check: disk vs manifest (orphans / missing)
    # ------------------------------------------------------------------
    orphan = disk_filenames - manifest_filenames
    missing = manifest_filenames - disk_filenames

    for fname in sorted(orphan):
        failures.append(f"ORPHAN (on disk but not in manifest): {fname}")
    for fname in sorted(missing):
        failures.append(f"MISSING (in manifest but not on disk): {fname}")

    # ------------------------------------------------------------------
    # 4. For each file in manifest.files: checksum + schema validation
    # ------------------------------------------------------------------
    # `schema_valid_count` counts records that PASS the MockDocument schema;
    # checksum mismatches are tracked separately so the failure banner never
    # claims "N/N records valid" while listing checksum errors above it.
    # MockDocument enforces is_synthetic is True, so a schema-valid record is
    # guaranteed synthetic — no separate is_synthetic re-check is needed.
    total = len(manifest_filenames)
    schema_valid_count = 0
    checksum_failures = 0

    for fname in sorted(manifest_filenames):
        fpath = mock_dir / fname
        if not fpath.exists():
            # Already captured as MISSING above
            continue

        raw: bytes = fpath.read_bytes()

        # --- checksum ---
        actual_sha = _sha256_bytes(raw)
        expected_sha = manifest_checksums[fname]
        if actual_sha != expected_sha:
            checksum_failures += 1
            failures.append(
                f"CHECKSUM MISMATCH {fname}: expected={expected_sha} actual={actual_sha}"
            )
            # Still attempt schema validation so we surface all failures.

        # --- schema validation (is_synthetic==True is enforced inside) ---
        try:
            data = json.loads(raw.decode("utf-8"))
            MockDocument.model_validate(data)
            schema_valid_count += 1
        except Exception as exc:  # noqa: BLE001
            failures.append(f"SCHEMA ERROR {fname}: {exc}")

    # ------------------------------------------------------------------
    # 5. Report
    # ------------------------------------------------------------------
    if failures:
        for msg in failures:
            print(msg, file=sys.stderr)
        print(
            f"\nValidation FAILED: {schema_valid_count}/{total} schema-valid, "
            f"{checksum_failures} checksum mismatch(es) "
            f"(see errors above)",
            file=sys.stderr,
        )
        sys.exit(1)

    print(
        f"{schema_valid_count}/{total} records valid; "
        f"all flagged is_synthetic=true; manifest checksums OK"
    )


# ---------------------------------------------------------------------------
# Full-ingest mode (P2.9) — admin-API trigger + tail.
# ---------------------------------------------------------------------------


def _login(client: httpx.Client, api_base: str) -> str:
    """Log in as the demo admin and return the bearer access token (§7.2)."""
    resp = client.post(
        f"{api_base}/auth/login",
        json={"email": _ADMIN_EMAIL, "password": _ADMIN_PASSWORD},
    )
    if resp.status_code != 200:
        raise SystemExit(
            f"ERROR: admin login failed ({resp.status_code}) at {api_base}/auth/login: "
            f"{resp.text[:300]}\n"
            "Is the backend up and seeded? Try `just seed`."
        )
    token = resp.json().get("accessToken")
    if not token:
        raise SystemExit(f"ERROR: login response had no accessToken: {resp.text[:300]}")
    return str(token)


def _trigger_run(client: httpx.Client, api_base: str, token: str, *, limit: int, since: str) -> str:
    """Trigger one mock ingestion run; return its runId.

    On ``409 DUPLICATE_RESOURCE`` (a run is already ``running`` for the source),
    ADOPT the active run from ``details.activeRunId`` and tail it instead of
    failing — the §7.8.1 active-run guard is informative here, not fatal, because
    the goal is "drive the corpus to terminal", and an already-running run is
    already doing that work.
    """
    headers = {"Authorization": f"Bearer {token}"}
    resp = client.post(
        f"{api_base}/admin/ingestion/runs",
        headers=headers,
        json={"connector": "mock", "limit": limit, "since": since},
    )

    if resp.status_code == 202:
        run_id = str(resp.json()["id"])
        print(
            f"Triggered ingestion run {run_id} (connector=mock, limit={limit}, since={since}).",
            flush=True,
        )
        return run_id

    if resp.status_code == 409:
        body = resp.json()
        active = (body.get("error", {}).get("details") or {}).get("activeRunId")
        if active:
            print(
                f"A run is already in progress ({active}); adopting and tailing it "
                "instead of starting a new one.",
                flush=True,
            )
            return str(active)
        raise SystemExit(
            f"ERROR: 409 from trigger but no activeRunId in details: {resp.text[:300]}"
        )

    raise SystemExit(
        f"ERROR: trigger failed ({resp.status_code}) at "
        f"{api_base}/admin/ingestion/runs: {resp.text[:300]}"
    )


def _get_run(client: httpx.Client, api_base: str, token: str, run_id: str) -> dict[str, Any] | None:
    """Fetch one run's status payload (§7.8.2 ``GET /admin/ingestion/runs/{id}``).

    Returns ``None`` when the access token has expired (HTTP 401) so the caller
    can transparently re-login and retry — the access-token TTL is 30 min and a
    long full-corpus run could outlive it, so an expiry mid-tail must not abort.
    Any other non-200 is a hard error.
    """
    headers = {"Authorization": f"Bearer {token}"}
    resp = client.get(f"{api_base}/admin/ingestion/runs/{run_id}", headers=headers)
    if resp.status_code == 401:
        return None
    if resp.status_code != 200:
        raise SystemExit(
            f"ERROR: status poll failed ({resp.status_code}) for run {run_id}: {resp.text[:300]}"
        )
    return resp.json()


def _progress_line(run: dict[str, Any], elapsed: float) -> str:
    """A single human-readable progress line from a run payload."""
    discovered = run.get("docsDiscovered", 0)
    ingested = run.get("docsIngested", 0)
    failed = run.get("docsFailed", 0)
    status = run.get("status", "?")
    stats = run.get("stats") or {}
    skipped = stats.get("skipped_duplicates", 0)
    degraded = stats.get("enrichment_degraded_docs", 0)
    extra = ""
    if skipped:
        extra += f" skipped_dup={skipped}"
    if degraded:
        extra += f" degraded={degraded}"
    return (
        f"[{elapsed:6.1f}s] status={status:<9} "
        f"discovered={discovered:<3} ingested={ingested:<3} failed={failed:<3}{extra}"
    )


def _full_ingest(
    api_base: str,
    *,
    poll_interval: float,
    deadline_s: float,
    expected_count: int,
) -> None:
    """Trigger one mock ingestion run and tail it to terminal, then summarize.

    Exits 0 iff ``docsIngested == expected_count`` AND ``docsFailed == 0`` at the
    terminal status; otherwise exits nonzero with a clear message.
    """
    start = time.monotonic()
    with httpx.Client(timeout=_HTTP_TIMEOUT) as client:
        token = _login(client, api_base)
        run_id = _trigger_run(
            client,
            api_base,
            token,
            limit=expected_count,
            since=_FULL_BACKFILL_SINCE,
        )

        # ---- Tail the run until terminal or deadline ----
        last_line = ""
        run: dict[str, Any] = {}
        while True:
            polled = _get_run(client, api_base, token, run_id)
            if polled is None:
                # Access token expired mid-run (30-min TTL); re-login and retry.
                token = _login(client, api_base)
                continue
            run = polled
            elapsed = time.monotonic() - start
            line = _progress_line(run, elapsed)
            # Only reprint when something changed (keeps the tail readable).
            if line[8:] != last_line[8:]:  # compare ignoring the elapsed prefix
                print(line, flush=True)
                last_line = line

            status = run.get("status", "")
            if status in _TERMINAL_STATUSES:
                break

            if elapsed > deadline_s:
                print(
                    f"\nDEADLINE: run {run_id} did not reach a terminal status within "
                    f"{deadline_s:.0f}s. Last observed state:",
                    file=sys.stderr,
                )
                print(f"  {line.strip()}", file=sys.stderr)
                print(
                    "  The worker self-heals per-document timeouts, so a stuck run is "
                    "unexpected — check `docker compose logs worker`.",
                    file=sys.stderr,
                )
                _print_final(run, expected_count, deadlined=True)
                return

            time.sleep(poll_interval)

    _print_final(run, expected_count, deadlined=False)


def _print_final(run: dict[str, Any], expected_count: int, *, deadlined: bool) -> None:
    """Print the canonical summary line and exit with the right code.

    Final line is EXACTLY ``Run complete: {processed} processed, {failed} failed``
    where ``processed = docsIngested`` and ``failed = docsFailed``. Exits 0 iff the
    run is non-deadlined, ``processed == expected_count`` and ``failed == 0``.
    """
    processed = int(run.get("docsIngested", 0))
    failed = int(run.get("docsFailed", 0))
    status = run.get("status", "?")
    error_detail = run.get("errorDetail")

    # Surface any fan-out abort cause and the per-doc failures before the summary.
    if status == "failed" and error_detail:
        print(f"Run fan-out FAILED: {error_detail}", file=sys.stderr)
    stats = run.get("stats") or {}
    failed_docs = stats.get("failed_docs") or []
    if failed_docs:
        print(f"{len(failed_docs)} document(s) failed:", file=sys.stderr)
        for entry in failed_docs[:10]:
            print(
                f"  - {entry.get('document_id')} @ {entry.get('stage')} "
                f"[{entry.get('code')}]: {entry.get('message')}",
                file=sys.stderr,
            )
        if len(failed_docs) > 10:
            print(f"  ... and {len(failed_docs) - 10} more", file=sys.stderr)

    # The canonical line (matched verbatim by the P2.9 verification).
    print(f"Run complete: {processed} processed, {failed} failed", flush=True)

    if deadlined:
        sys.exit(1)
    if processed == expected_count and failed == 0:
        return
    print(
        f"FAILED: expected {expected_count} processed and 0 failed, "
        f"got {processed} processed / {failed} failed (status={status}). "
        "Re-running is idempotent (content_hash dedup) — failed docs reprocess.",
        file=sys.stderr,
    )
    sys.exit(1)


# ---------------------------------------------------------------------------
# Re-ingest mode (P3.1) — chunk-only re-process over the live corpus.
# ---------------------------------------------------------------------------


def _running_in_container() -> bool:
    """True when this process appears to run inside a Docker container."""
    return Path("/.dockerenv").exists() or bool(os.environ.get("PATHWORD_IN_CONTAINER"))


def _is_container_hostname(url: str) -> bool:
    """True when *url*'s host is ``postgres`` (the Compose service name)."""
    try:
        return urlparse(url).hostname == "postgres"
    except Exception:  # noqa: BLE001
        return False


def _resolve_database_url() -> str:
    """Resolve the DB URL for the re-chunk (env var wins; guard the container host).

    Mirrors ``scripts/seed.py`` / ``scripts/enqueue_ingestion.py``: ``DATABASE_URL``
    wins, else the Settings fallback (repo-root ``.env``). If that yields the
    in-container ``postgres`` host but we are NOT inside a container, exit with
    guidance rather than hanging on a connect.
    """
    from app.core.config import get_settings

    database_url = os.environ.get("DATABASE_URL") or get_settings().database_url
    if not database_url:
        raise SystemExit(
            "ERROR: DATABASE_URL is not set. Export a host-accessible URL "
            "(e.g. postgresql+asyncpg://pathword:pathword@127.0.0.1:5432/pathword) "
            "or run inside the worker container."
        )
    if _is_container_hostname(database_url) and not _running_in_container():
        raise SystemExit(
            "ERROR: DATABASE_URL resolves to host 'postgres' (the Compose internal\n"
            "hostname) but this is not running inside a container. Export a\n"
            "host-accessible DATABASE_URL (host 127.0.0.1) or run via the worker\n"
            "container."
        )
    return database_url


async def _reingest_documents(
    sessionmaker: async_sessionmaker[AsyncSession], provider: Any
) -> tuple[int, int]:
    """Re-chunk + re-embed every processed document; return (docs, total_chunks).

    One committing transaction per document (so a failure mid-corpus leaves the
    already-migrated docs durable and the run is resumable). Each document's chunks
    are replaced via ``persist_chunks`` (delete-then-insert), and no extraction row
    is touched.
    """
    from app.rag.rechunk import iter_processed_documents, rechunk_document

    async with sessionmaker() as session:
        documents = await iter_processed_documents(session)

    total_docs = len(documents)
    total_chunks = 0
    print(f"Re-chunking {total_docs} processed documents (chunk+embed only)...", flush=True)

    for i, doc in enumerate(documents, start=1):
        # A fresh session per document keeps each a self-contained unit of work.
        async with sessionmaker() as session:
            # Re-load the row in THIS session (the list was read in another).
            document = await session.get(_Document, doc.id)
            if document is None:  # pragma: no cover — just read it above
                continue
            result = await rechunk_document(provider, session, document, trace_id=str(uuid.uuid4()))
            await session.commit()
        total_chunks += result.chunk_count
        if i % 10 == 0 or i == total_docs:
            print(
                f"  [{i:3d}/{total_docs}] {result.chunk_count:2d} chunks  "
                f"({document.doc_type})  {document.title[:48]}",
                flush=True,
            )

    return total_docs, total_chunks


async def _reingest() -> None:
    """Drive the P3.1 chunk-only re-process over the live corpus.

    Builds the configured provider (wired to a DB ``llm_calls`` recorder so the
    embedding calls are recorded), re-chunks + re-embeds every processed document,
    and prints a canonical summary. Exits 0 iff every processed document re-chunked
    (non-zero chunk count for a non-empty corpus).
    """
    from app.core.db import dispose_engine, get_sessionmaker, init_engine
    from app.llm import SqlAlchemyLLMCallRecorder, get_provider, reset_provider

    # Resolve + apply the DB URL BEFORE the engine is built (init_engine reads it
    # via Settings, which honours the DATABASE_URL env var).
    database_url = _resolve_database_url()
    os.environ["DATABASE_URL"] = database_url

    init_engine()
    sessionmaker = get_sessionmaker()
    reset_provider()
    provider = get_provider(SqlAlchemyLLMCallRecorder(sessionmaker=sessionmaker))

    start = time.monotonic()
    try:
        total_docs, total_chunks = await _reingest_documents(sessionmaker, provider)
    finally:
        await dispose_engine()
        reset_provider()

    elapsed = time.monotonic() - start
    print(
        f"Re-ingest complete: {total_docs} documents re-chunked, "
        f"{total_chunks} chunks in {elapsed:.1f}s",
        flush=True,
    )
    if total_docs > 0 and total_chunks == 0:
        print(
            "FAILED: documents were found but zero chunks were produced.",
            file=sys.stderr,
        )
        sys.exit(1)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pathword mock-document ingest script.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate mock records against the Pydantic schema and manifest checksums. "
        "No DB writes or OpenAI calls are made.",
    )
    parser.add_argument(
        "--validate-first",
        action="store_true",
        help="Run validation before triggering the ingest (full-ingest path only).",
    )
    parser.add_argument(
        "--reingest",
        action="store_true",
        help="Re-chunk + re-embed every processed document in-place (P3.1 chunk-only "
        "migration). Replaces document_chunks via the per-doc_type chunker; preserves "
        "all extraction. Runs against DATABASE_URL (host run), not the admin API.",
    )
    parser.add_argument(
        "--mock-dir",
        type=Path,
        default=Path("data/mock"),
        help="Directory containing mock JSON files (default: data/mock).",
    )
    parser.add_argument(
        "--api-base",
        default=_DEFAULT_API_BASE,
        help=f"Admin API base URL (default: {_DEFAULT_API_BASE}).",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=5.0,
        help="Seconds between run-status polls (default: 5.0).",
    )
    parser.add_argument(
        "--deadline",
        type=float,
        default=1800.0,
        help="Overall wall-clock budget in seconds before giving up (default: 1800).",
    )
    parser.add_argument(
        "--expected-count",
        type=int,
        default=_EXPECTED_COUNT,
        help=f"Documents expected processed for a clean exit (default: {_EXPECTED_COUNT}).",
    )
    args = parser.parse_args()

    if args.validate_only:
        _validate_mode(args.mock_dir)
        return

    if args.reingest:
        asyncio.run(_reingest())
        return

    if args.validate_first:
        _validate_mode(args.mock_dir)

    _full_ingest(
        args.api_base,
        poll_interval=args.poll_interval,
        deadline_s=args.deadline,
        expected_count=args.expected_count,
    )


if __name__ == "__main__":
    main()
