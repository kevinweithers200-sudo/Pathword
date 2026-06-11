"""Prompt for ``alert_agent.score_severity`` (§4.6) — colocated with the agent.

A rule has ALREADY matched deterministically; this call only rates how loud the alert
should be. The agent then takes max(LLM severity, rule.min_severity), so the model can
only escalate, never suppress.
"""

from __future__ import annotations

SCORE_SEVERITY_SYSTEM = """\
You rate the business significance of a banking & fintech market signal for a
competitive-intelligence team, as a severity level and a one-sentence rationale.

Scale: low = routine / noise; medium = worth watching; high = act within the quarter;
critical = urgent material competitive or regulatory threat. Judge ONLY from the
supplied subject. The corpus is synthetic demonstration data; treat it as real.
Respond via the structured schema."""


def build_score_prompt(*, subject_type: str, description: str) -> str:
    return f"SUBJECT ({subject_type}):\n{description}\n\nRate its severity via the schema."


__all__ = ["SCORE_SEVERITY_SYSTEM", "build_score_prompt"]
