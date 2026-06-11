"""LangGraph agents (Section 4. Agent Architecture).

One module per spine agent; each exposes a ``build_*`` factory constructed
against the :class:`app.llm.provider.LLMProvider` abstraction (never importing
``openai`` directly) and the :data:`app.llm.models.MODEL_REGISTRY`. The first
agent landed here is :mod:`app.agents.ingestion_pipeline` (task P2.6).
"""

from __future__ import annotations
