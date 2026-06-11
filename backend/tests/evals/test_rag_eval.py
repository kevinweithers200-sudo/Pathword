"""The RAG eval as a pytest module (§12.4 / §6.5.4) — a THIN wrapper over the
shared harness in :mod:`app.evals.runner`.

Marked ``@pytest.mark.evals`` so it is DESELECTED by the default ``uv run pytest``
run (the same deselection as ``@pytest.mark.integration``) — it hits the real OpenAI
API, costs low-single-digit dollars, and needs the live ingested corpus + an OpenAI
key. Run it explicitly with ``uv run pytest -m evals`` (or via
``scripts/eval_rag.py``).

It reads like a normal test failure: the assertion message names the exact gate(s)
that missed with their metric values, so a regression is diagnosable from the report.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.evals.runner import render_markdown_table, run_eval
from app.llm import SqlAlchemyLLMCallRecorder, get_provider, reset_provider

pytestmark = pytest.mark.evals

# The single canonical dataset location (§12.4.1).
_DATASET = Path(__file__).resolve().parent / "datasets" / "golden_questions.jsonl"


def _live_database_url() -> str:
    """The LIVE (ingested) corpus DB URL — NOT the throwaway pathword_test DB.

    The eval must run against the populated ``pathword`` corpus, so it reads
    ``EVAL_DATABASE_URL`` / ``DATABASE_URL`` and refuses to fall back to a test DB.
    """
    url = os.getenv("EVAL_DATABASE_URL") or os.getenv("DATABASE_URL")
    if not url:
        pytest.skip(
            "EVAL_DATABASE_URL / DATABASE_URL not set — the RAG eval needs the live "
            "ingested corpus (host: 127.0.0.1, not the in-container 'postgres' host)."
        )
    return url


async def test_rag_eval_gates() -> None:
    """Run the full RAG eval over the 50-question golden set; assert the §12.4.2 gates."""
    if not os.getenv("OPENAI_API_KEY") and not _has_settings_key():
        pytest.skip("No OpenAI key available for the LLM-judge eval.")

    database_url = _live_database_url()
    reset_provider()
    engine = create_async_engine(database_url)
    sessionmaker = async_sessionmaker(engine, expire_on_commit=False)
    provider = get_provider(SqlAlchemyLLMCallRecorder(sessionmaker=sessionmaker))
    try:
        async with sessionmaker() as session:
            result = await run_eval(provider, session, dataset_path=str(_DATASET))
    finally:
        await engine.dispose()
        reset_provider()

    failed = [name for name, g in result.gates.items() if g.gating and not g.passed]
    assert result.gates_passed, (
        "RAG eval gates FAILED: "
        + ", ".join(
            f"{name}={result.gates[name].value} (need {result.gates[name].op} "
            f"{result.gates[name].threshold})"
            for name in failed
        )
        + "\n\n"
        + render_markdown_table(result)
    )


def _has_settings_key() -> bool:
    """Whether an OpenAI key is resolvable from Settings (repo-root .env)."""
    try:
        from app.core.config import get_settings

        return bool(get_settings().openai_api_key)
    except Exception:  # noqa: BLE001
        return False
