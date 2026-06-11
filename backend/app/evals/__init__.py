"""RAG evaluation harness (§12.4).

The shared eval code imported by BOTH the standalone CLI (``scripts/eval_rag.py``)
and the pytest wrapper (``backend/tests/evals/test_rag_eval.py``), per §12.4.3's
"share the same harness code". Lives under ``backend/app/evals/`` (an importable
app subpackage) rather than under ``scripts/`` or ``tests/`` so both entry points
import it the same way they import the rest of ``app.*``.

Modules:

- :mod:`app.evals.dataset` — the golden-question record model, the JSONL loader,
  and the ``doc-mock-NNNN -> documents.id`` resolver (fails loudly on any gold id
  that cannot be resolved to a live ``documents`` row).
- :mod:`app.evals.prompts` — the VERSIONED LLM-judge rubric prompts (faithfulness,
  answer relevance, citation precision) + their Pydantic verdict schemas, kept in
  git so metric drift is attributable to pipeline changes, not rubric changes.
- :mod:`app.evals.metrics` — PURE, unit-testable metric computations (recall@10,
  MRR, citation validity/recall/precision aggregation, refusal correctness).
- :mod:`app.evals.gates` — the §12.4.2 threshold table + ``apply_gates``.
- :mod:`app.evals.runner` — the orchestration that runs ``embed_and_search`` +
  ``run_research`` + the judge calls per question and assembles the report.
"""

from __future__ import annotations
