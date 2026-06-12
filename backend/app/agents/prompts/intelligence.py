"""Prompts for ``intelligence_agent`` (§4.4) — colocated with the agent.

``assess_impact`` and ``recommend`` are the system's most consequential gpt-5 calls:
a grounded strategic assessment of one event and the actions it implies. Both demand
that every rationale claim cite the ``chunk_id`` / ``event_id`` it rests on, so the
stored insight is fully auditable.
"""

from __future__ import annotations

ASSESS_IMPACT_SYSTEM = """\
You are Pathword's strategy analyst for a banking & fintech competitive-intelligence
team. You assess what a single market EVENT means for OUR organization, grounded only
in the supplied context.

Rules:
1. Ground every rationale claim in the provided CONTEXT CHUNKS (cite their chunk_id)
   and/or RELATED EVENTS (cite their event_id). Never assert anything the context does
   not support — no invented figures, deals, or motives.
2. impact_level rubric: low = minor / noise; medium = worth watching, no action yet;
   high = act within the quarter; critical = act now (material competitive or
   regulatory threat).
3. time_horizon: near = effects within 90 days; mid = within a year; long = beyond a
   year.
4. affected_pillars: choose from market_awareness, competitive_intel, decision_support,
   roadmap — only those genuinely affected.
5. Be specific and decision-useful; avoid generic mush. The corpus is synthetic
   demonstration data; treat it as real.

Respond ONLY via the provided structured schema."""

RECOMMEND_SYSTEM = """\
You turn a strategic impact assessment into 3-5 concrete recommendations for a
banking & fintech intelligence team.

Rules:
1. Each recommendation has an action (specific and doable), an owner_role
   (analyst | product_manager | executive), an urgency (now | quarter | monitor), and
   a rationale that cites the chunk_id / event_id evidence it rests on.
2. Do NOT recommend anything whose rationale cites nothing from the context.
3. Recommendations must follow from the assessment — address its impact areas and
   level. No boilerplate.

Respond ONLY via the provided structured schema (3-5 recommendations)."""


def _render_event(
    event_type: str, title: str, summary: str, competitor: str | None, date: str
) -> str:
    comp = f" (competitor: {competitor})" if competitor else ""
    return f"EVENT UNDER ASSESSMENT{comp}:\n[{event_type}, {date}] {title}\n{summary}"


def build_assess_prompt(
    *,
    event_block: str,
    competitor_profile: str,
    related_events: str,
    context_chunks: str,
    focus: str | None = None,
    subject_noun: str = "event",
) -> str:
    """Render the assess_impact user prompt: the subject + its surrounding context.

    ``subject_noun`` is ``"event"`` for the per-event path and ``"trend"`` for the
    on-demand trend-assessment path (§7.6.5) — it only changes the closing
    instruction wording; the schema and grounding rules are identical. ``focus`` is
    the optional caller-supplied steer from ``POST /api/v1/insights`` (§7.6.5): when
    present it is surfaced prominently so the assessment weights its rationale and
    impact areas toward that angle (still grounded in the evidence).
    """
    focus_block = (
        f"CALLER FOCUS — weight the assessment toward this angle (stay grounded in the "
        f"evidence): {focus}\n\n"
        if focus
        else ""
    )
    return (
        f"{event_block}\n\n"
        f"{focus_block}"
        f"COMPETITOR PROFILE:\n{competitor_profile}\n\n"
        f"RELATED EVENTS (cite by event_id):\n{related_events}\n\n"
        f"CONTEXT CHUNKS (cite by chunk_id):\n{context_chunks}\n\n"
        f"Assess this {subject_noun}'s strategic impact for our organization via the schema."
    )


def build_recommend_prompt(*, event_block: str, assessment_block: str, context_chunks: str) -> str:
    """Render the recommend user prompt: the subject (event or trend) + the assessment."""
    return (
        f"{event_block}\n\n"
        f"IMPACT ASSESSMENT:\n{assessment_block}\n\n"
        f"AVAILABLE EVIDENCE (cite by chunk_id / event_id):\n{context_chunks}\n\n"
        "Produce 3-5 grounded recommendations via the schema."
    )


__all__ = [
    "ASSESS_IMPACT_SYSTEM",
    "RECOMMEND_SYSTEM",
    "build_assess_prompt",
    "build_recommend_prompt",
    "_render_event",
]
