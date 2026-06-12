"""Unit tests for the intelligence_agent assess prompt — focus plumbing (§7.6.5)."""

from __future__ import annotations

from app.agents.prompts.intelligence import build_assess_prompt


def _kwargs() -> dict[str, str]:
    return {
        "event_block": "EVENT: a launch",
        "competitor_profile": "Acme: 3 related events",
        "related_events": "(none)",
        "context_chunks": "[chunk_id: x] body",
    }


def test_assess_prompt_surfaces_caller_focus() -> None:
    prompt = build_assess_prompt(**_kwargs(), focus="exposure for our embedded lending roadmap")
    assert "CALLER FOCUS" in prompt
    assert "exposure for our embedded lending roadmap" in prompt


def test_assess_prompt_omits_focus_block_when_absent() -> None:
    assert "CALLER FOCUS" not in build_assess_prompt(**_kwargs())
    assert "CALLER FOCUS" not in build_assess_prompt(**_kwargs(), focus=None)
