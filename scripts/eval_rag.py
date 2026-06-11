"""RAG eval CLI — the standalone runner over the golden set (§12.4.3).

The one and only runner signature from the plan (§12.4.3)::

    uv run python scripts/eval_rag.py \
      --dataset backend/tests/evals/datasets/golden_questions.jsonl \
      --report out/eval_report.json \
      [--gate]

It is a THIN wrapper over :mod:`app.evals.runner` (the harness shared with the
pytest module, ``backend/tests/evals/test_rag_eval.py``). It:

- bootstraps the engine / sessionmaker / OpenAIProvider(+SqlAlchemyLLMCallRecorder)
  exactly like ``scripts/seed.py`` (DATABASE_URL resolution + the ``postgres``-host
  guard; OpenAI key from the repo-root ``.env`` via Settings),
- runs the eval over ``--dataset``,
- prints a markdown metrics table to stdout,
- writes per-question records + the aggregate to ``--report``,
- and, with ``--gate``, exits NON-ZERO on any HARD-gate breach (citation-recall is
  report-only and never affects the exit code).

A ``--retrieval-only`` mode runs only the deterministic retrieval pass (embedding
only, ~negligible cost) so retrieval gates can be cleared before any judge spend.
This flag is an iteration aid; the canonical signature above is unchanged.

Cost note: a full run hits the real OpenAI API (one research turn + three gpt-5
judge calls per question) and costs low single-digit dollars (§6.5.4). The total is
printed and written to the report from the ``llm_calls.cost_usd`` aggregation.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlparse

# Make the backend package importable when running from the repo root (same pattern
# as scripts/seed.py / scripts/ingest_mock.py).
_BACKEND = Path(__file__).resolve().parents[1] / "backend"
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))


def _running_in_container() -> bool:
    return Path("/.dockerenv").exists() or bool(os.environ.get("PATHWORD_IN_CONTAINER"))


def _is_container_hostname(url: str) -> bool:
    try:
        return urlparse(url).hostname == "postgres"
    except Exception:  # noqa: BLE001
        return False


def _resolve_database_url() -> str:
    """Resolve the DB URL (env var wins; guard the in-container ``postgres`` host)."""
    from app.core.config import get_settings

    database_url = os.environ.get("DATABASE_URL") or get_settings().database_url
    if not database_url:
        raise SystemExit(
            "ERROR: DATABASE_URL is not set. Export a host-accessible URL, e.g.:\n"
            "  $env:DATABASE_URL='postgresql+asyncpg://pathword:pathword@127.0.0.1:5432/pathword'"
        )
    if _is_container_hostname(database_url) and not _running_in_container():
        raise SystemExit(
            "ERROR: DATABASE_URL resolves to host 'postgres' (the Compose internal\n"
            "hostname) but this is not running inside a container. Export a\n"
            "host-accessible DATABASE_URL (host 127.0.0.1)."
        )
    return database_url


async def _amain(args: argparse.Namespace) -> int:
    from app.core.db import dispose_engine, get_sessionmaker, init_engine
    from app.evals.runner import render_markdown_table, run_eval
    from app.llm import SqlAlchemyLLMCallRecorder, get_provider, reset_provider

    database_url = _resolve_database_url()
    os.environ["DATABASE_URL"] = database_url

    init_engine()
    sessionmaker = get_sessionmaker()
    reset_provider()
    provider = get_provider(SqlAlchemyLLMCallRecorder(sessionmaker=sessionmaker))

    def _progress(i: int, n: int, qid: str) -> None:
        print(f"  [{i:2d}/{n}] {qid}", file=sys.stderr, flush=True)

    try:
        async with sessionmaker() as session:
            result = await run_eval(
                provider,
                session,
                dataset_path=args.dataset,
                retrieval_only=args.retrieval_only,
                on_progress=_progress,
            )
    finally:
        await dispose_engine()
        reset_provider()

    # Markdown table to stdout.
    print()
    print(render_markdown_table(result))
    print()

    # Write the report (per-question records + aggregate).
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(result.as_dict(), indent=2), encoding="utf-8")
    print(f"Wrote report: {report_path}", file=sys.stderr)

    if args.gate and not result.gates_passed:
        failed = [
            name for name, g in result.gates.items() if g.gating and not g.passed
        ]
        print(
            f"GATE FAILED: hard gate(s) breached: {failed}",
            file=sys.stderr,
        )
        return 1
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Pathword RAG eval runner (§12.4).")
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to the golden-questions JSONL "
        "(backend/tests/evals/datasets/golden_questions.jsonl).",
    )
    parser.add_argument(
        "--report",
        required=True,
        help="Path to write the per-question JSON report (e.g. out/eval_report.json).",
    )
    parser.add_argument(
        "--gate",
        action="store_true",
        help="Apply the §12.4.2 threshold table; exit non-zero on any HARD-gate breach.",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Run ONLY the deterministic retrieval pass (embedding-only, cheap) to "
        "clear recall@10 / MRR before any judge spend. Not part of the canonical "
        "signature; an iteration aid.",
    )
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_amain(args)))


if __name__ == "__main__":
    main()
