"""The extraction eval as a pytest module (P4) — runs the real LLM extraction.

Marked ``@pytest.mark.evals`` so it is DESELECTED by the default ``uv run pytest``
gate (like ``test_rag_eval.py``): it hits the real OpenAI API (3 mini extraction
calls per labeled doc), costs a few cents, and needs an OpenAI key. Run it
explicitly with ``uv run pytest -m evals``.

Unlike the RAG eval it needs NO database — extraction runs purely on the document
text from ``labeled_docs.jsonl`` (a ``NullLLMCallRecorder`` swallows the usage
rows). The assertion message names the exact F1 gate(s) that missed, with values.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from app.evals.extraction import load_labeled_docs, render_report, run_extraction_eval
from app.llm import NullLLMCallRecorder, get_provider, reset_provider

pytestmark = pytest.mark.evals

_DATASET = Path(__file__).resolve().parent / "datasets" / "labeled_docs.jsonl"


def _has_settings_key() -> bool:
    """Whether an OpenAI key is resolvable from Settings (repo-root .env)."""
    try:
        from app.core.config import get_settings

        return bool(get_settings().openai_api_key)
    except Exception:  # noqa: BLE001
        return False


async def test_extraction_eval_gates() -> None:
    """Run extraction over the 30-doc gold set; assert the entity/topic/event F1 gates."""
    if not os.getenv("OPENAI_API_KEY") and not _has_settings_key():
        pytest.skip("No OpenAI key available for the extraction eval.")

    docs = load_labeled_docs(_DATASET)
    reset_provider()
    provider = get_provider(NullLLMCallRecorder())
    try:
        result = await run_extraction_eval(provider, docs)
    finally:
        reset_provider()

    # Always surface the table (pass or fail) so a run is self-documenting under -s.
    print("\n" + render_report(result))

    failed = [
        f"{name}={value:.3f} (need >= {threshold:.2f})"
        for name, (value, threshold, passed) in result.gates.items()
        if not passed
    ]
    assert result.gates_passed, (
        "Extraction eval gates FAILED: " + ", ".join(failed) + "\n\n" + render_report(result)
    )
