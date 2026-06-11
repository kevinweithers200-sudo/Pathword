"""Prompts for ``summarization_agent`` (§4.3) — colocated with the agent.

Three stages: label each document cluster (gpt-5-mini), summarize each cluster into a
briefing section (gpt-5-mini), then compose the persona briefing (gpt-5). The persona
differences live ONLY in the compose step (§4.3 decision: cluster once, compose per
persona).
"""

from __future__ import annotations

CLUSTER_LABEL_SYSTEM = """\
You name a cluster of related banking & fintech news documents for an intelligence
briefing. Given the document titles, return a short story headline and the single
dominant topic. Use ONLY the titles provided; do not invent. Respond via the schema."""

SECTION_SUMMARY_SYSTEM = """\
You summarize a cluster of related banking & fintech documents into one briefing
section for analysts. Return a section headline and 3-5 fact bullets. Each bullet is a
single concrete fact grounded ONLY in the supplied documents, tagged with the
source_document_ids it came from. Never invent figures, companies, or events. Respond
via the schema."""

# Persona lenses for the compose step (§4.3).
PERSONA_INSTRUCTIONS = {
    "analyst": (
        "Audience: a competitive-intelligence ANALYST. Give exhaustive coverage with "
        "entity-level detail (companies, products, figures, dates). Organize by story; "
        "keep every section's facts."
    ),
    "product_manager": (
        "Audience: a PRODUCT MANAGER. Lead with the product/roadmap lens — launches, "
        "capabilities, pricing, and capability deltas vs our roadmap. De-emphasize "
        "items with no product relevance."
    ),
    "executive": (
        "Audience: an EXECUTIVE. Deliver a one-screen strategic digest leading with the "
        "biggest THREATS and OPPORTUNITIES and the 'so what'. Be concise; omit minor items."
    ),
}


def build_cluster_label_prompt(titles: str) -> str:
    return f"DOCUMENT TITLES IN THIS CLUSTER:\n{titles}\n\nName this cluster via the schema."


def build_section_summary_prompt(label_headline: str, documents: str) -> str:
    """``documents`` is a block of ``[document_id: <id>] "<title>": <summary>`` lines."""
    return (
        f"CLUSTER: {label_headline}\n\n"
        f"DOCUMENTS (cite bullets by document_id):\n{documents}\n\n"
        "Summarize this cluster into a briefing section via the schema."
    )


def build_compose_prompt(*, persona: str, briefing_date: str, sections_block: str) -> str:
    """Render the compose prompt for one persona from the shared section summaries."""
    instructions = PERSONA_INSTRUCTIONS.get(persona, PERSONA_INSTRUCTIONS["analyst"])
    return (
        f"DAILY INTELLIGENCE BRIEFING — {briefing_date}\n\n"
        f"{instructions}\n\n"
        f"SECTIONS (the shared facts; compose from these only):\n{sections_block}\n\n"
        "Compose the persona briefing (headline + markdown body) via the schema. "
        "Ground every claim in the sections; do not add facts beyond them."
    )


__all__ = [
    "CLUSTER_LABEL_SYSTEM",
    "SECTION_SUMMARY_SYSTEM",
    "PERSONA_INSTRUCTIONS",
    "build_cluster_label_prompt",
    "build_section_summary_prompt",
    "build_compose_prompt",
]
