"""Pathword mock-document ingest script (P2.2 / P2.9).

Usage
-----
Validate only (no DB writes, no OpenAI):
    uv run python scripts/ingest_mock.py --validate-only

Full ingest (P2.9 — not yet implemented):
    uv run python scripts/ingest_mock.py

Options
-------
--validate-only     Check every mock record against the Pydantic schema and
                    the manifest checksums.  Exits 0 on success, nonzero on
                    any failure.
--mock-dir PATH     Directory containing mock JSON files.
                    Default: data/mock

Running inside the backend container:
    python -m scripts.ingest_mock --validate-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Make the backend package importable when running from the repo root.
# (Same pattern as scripts/seed.py)
# ---------------------------------------------------------------------------
_BACKEND = Path(__file__).resolve().parents[1] / "backend"
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from app.schemas.mock_document import MockDocument  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_EXCLUDE = frozenset({"manifest.json", "GROUND_TRUTH.json"})


# ---------------------------------------------------------------------------
# Helpers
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
    disk_filenames: set[str] = {
        p.name
        for p in mock_dir.glob("*.json")
        if p.name not in _EXCLUDE
    }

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
                f"CHECKSUM MISMATCH {fname}: "
                f"expected={expected_sha} actual={actual_sha}"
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
        "--mock-dir",
        type=Path,
        default=Path("data/mock"),
        help="Directory containing mock JSON files (default: data/mock).",
    )
    args = parser.parse_args()

    if args.validate_only:
        _validate_mode(args.mock_dir)
        return

    # ------------------------------------------------------------------
    # TODO (P2.9): Full ingest — enqueue docs into the processing pipeline.
    # This requires the DB, Redis/ARQ queue, and optional OpenAI embeddings.
    # Implement in task P2.9 alongside MockSourceConnector.
    # ------------------------------------------------------------------
    print(
        "Full ingest mode is not yet implemented (planned for P2.9).\n"
        "Run with --validate-only to validate mock records.",
        file=sys.stderr,
    )
    sys.exit(1)


if __name__ == "__main__":
    main()
