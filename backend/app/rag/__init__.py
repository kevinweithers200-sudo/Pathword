"""RAG (retrieval-augmented generation) package — Section 6 of the plan.

One module per concern (Section 6 overview table):

- :mod:`app.rag.chunking` — structure-aware, token-bounded markdown chunker.
- :mod:`app.rag.embeddings` — batch embedding of chunks via
  :class:`app.llm.provider.LLMProvider` + idempotent persistence of
  ``document_chunks`` rows.

The query-side modules (retrieval, rerank, citations, presets, prompts) are
added in later phases.
"""

from __future__ import annotations
