"""RAG (retrieval-augmented generation) package — Section 6 of the plan.

One module per concern (Section 6 overview table):

- :mod:`app.rag.chunking` — structure-aware, token-bounded markdown chunker.
- :mod:`app.rag.embeddings` — batch embedding of chunks via
  :class:`app.llm.provider.LLMProvider` + idempotent persistence of
  ``document_chunks`` rows.
- :mod:`app.rag.retrieval` — hybrid pgvector + FTS retrieval fused with RRF.
- :mod:`app.rag.rerank` — optional gpt-5-mini listwise reranker (§6.3.3) behind
  the ``RERANK_ENABLED`` flag: scores the fused top-24 and keeps the top-8.

The remaining query-side modules (citations, presets, prompts) are added in later
phases.
"""

from __future__ import annotations
