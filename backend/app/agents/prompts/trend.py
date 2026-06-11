"""Prompt for ``trend_agent.describe_trend`` (§4.5) — colocated with the agent.

The detector has already established the trend statistically; this prompt asks
gpt-5-mini only to LABEL it from the supporting documents (descriptive, not
speculative), returning the structured :class:`~app.schemas.trend.TrendDescription`.
"""

from __future__ import annotations

DESCRIBE_TREND_SYSTEM = """\
You label market-intelligence trends for banking & fintech analysts. A statistical
detector has ALREADY found a significant rise in how often a topic or competitor is
mentioned across recent documents; your only job is to name and describe it.

Rules:
1. Use ONLY the supplied document titles/summaries and the velocity figures. Never
   add facts, companies, products, or causes the documents do not state.
2. The narrative is 2-3 sentences, descriptive: what is happening and which
   documents evidence it — not predictions or recommendations.
3. Pick the direction that best fits the baseline-vs-window figures: emerging (little
   to no prior baseline), accelerating (an established theme speeding up), or
   recurring (a theme that spikes periodically).
4. The corpus is synthetic demonstration data; treat it as real for labeling.

Respond ONLY via the provided structured schema."""


def build_describe_prompt(
    *,
    signal_type: str,
    key: str,
    z_score: float,
    window_count: int,
    baseline_mean: float,
    document_lines: str,
) -> str:
    """Render the user prompt: the velocity stats + the supporting documents.

    ``document_lines`` is a pre-rendered block of ``- "<title>" (<date>): <summary>``
    lines for the documents in the detection window (the evidence trail).
    """
    subject = f"topic '{key}'" if signal_type == "topic" else f"competitor '{key}'"
    return (
        f"DETECTED SIGNAL: {subject}\n"
        f"Velocity: {window_count} documents in the current 7-day window "
        f"(z-score {z_score:.1f}; trailing baseline ~{baseline_mean:.2f} documents/day).\n\n"
        f"SUPPORTING DOCUMENTS (your only source of facts):\n{document_lines}\n\n"
        "Name and describe this trend via the structured schema."
    )


__all__ = ["DESCRIBE_TREND_SYSTEM", "build_describe_prompt"]
