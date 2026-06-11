"""Unit tests for gpt-5-mini listwise reranking (§6.3.3, P3.4) — FakeLLMProvider, no spend.

Covers the rerank stage's behavioral contract with a deterministic fake provider
(no OpenAI call, no cost):

1. **Reorders by relevance** — a fixture whose grades disagree with the incoming
   RRF order produces an output ordered by (relevance desc, rrf_score desc), and
   ``top_n`` is respected.
2. **Fallback on failure** — a ``StructuredOutputError`` (and an
   ``LLMTerminalError``) on the rerank node degrades to the RRF top_n with NO
   scores and NO raise; a ``LLMRetryableError`` PROPAGATES (the caller owns retry).
3. **Timeout fallback (§6.3.3)** — a rerank call that blocks past the ~8s budget
   (``RERANK_TIMEOUT_S``, monkeypatched tiny + a ``delays`` node) is HARD-bounded
   by ``asyncio.timeout`` and degrades to the RRF top_n with null scores, no raise.
4. **Index robustness** — out-of-range / duplicate / missing indices never crash;
   an omitted candidate defaults to grade 0.
5. **24-in / 8-out** — feeding the full 24 fused candidates yields exactly 8.

Plus: the ``RERANK_ENABLED=false`` pass-through cut, the 0–1 score normalization,
the rrf_score tie-break, the schema's strict-mode / range constraints, that the
call is recorded with ``node='rerank'``, and that rerank passes the gpt-5-family
latency lever ``reasoning_effort`` (``"minimal"``) to the provider (P3.6).
"""

from __future__ import annotations

import uuid
from datetime import datetime

import pytest
from pydantic import ValidationError

from app.llm.provider import (
    InMemoryLLMCallRecorder,
    LLMCallContext,
    LLMRetryableError,
    LLMTerminalError,
    StructuredOutputError,
)
from app.rag import rerank as rerank_mod
from app.rag.rerank import (
    RERANK_TOP_N,
    RerankResult,
    RerankScore,
    rerank_candidates,
    rerank_candidates_with_scores,
)
from app.rag.retrieval import RetrievalCandidate
from tests.fakes.fake_provider import FakeLLMProvider

# A deterministic ctx for the rerank node (agent-agnostic — the search router uses
# agent='search', the research_agent uses agent='research_agent'; node='rerank').
CTX = LLMCallContext(trace_id=str(uuid.uuid4()), agent="search", node="rerank")
RERANK_KEY = ("search", "rerank")


def _candidate(*, text: str, rrf_score: float, chunk_index: int = 0) -> RetrievalCandidate:
    """A minimal RetrievalCandidate; only ``text`` / ``rrf_score`` matter for rerank.

    ``rrf_score`` drives the tie-break and the RRF-fallback order; the other fields
    are placeholders so the dataclass is well-formed.
    """
    return RetrievalCandidate(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        text=text,
        chunk_index=chunk_index,
        section_path="Body",
        doc_type="press_release",
        title=f"Doc {chunk_index}",
        url=None,
        published_at=datetime(2026, 1, 1),
        competitor_id=None,
        competitor_name=None,
        rrf_score=rrf_score,
        vector_rank=1,
        fts_rank=None,
        distance=0.2,
        fts_rank_score=None,
    )


def _ranking_payload(grades: dict[int, int]) -> dict[str, object]:
    """Build a RerankResult-shaped payload from an ``index -> grade`` mapping."""
    return {
        "ranking": [{"candidate_index": idx, "relevance": grade} for idx, grade in grades.items()]
    }


def _fake_with_ranking(grades: dict[int, int], **kwargs: object) -> FakeLLMProvider:
    """A FakeLLMProvider whose ``search::rerank`` node returns the given grades."""
    return FakeLLMProvider(
        structured={"search::rerank": _ranking_payload(grades)},
        **kwargs,  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------------
# 1. Reordering by relevance + top_n.
# ---------------------------------------------------------------------------


async def test_rerank_reorders_by_relevance() -> None:
    """A fixture that grades candidate #4 highest reorders it to the front.

    Incoming RRF order is c0..c4 (rrf descending); the model grades c4 highest, so
    the reranked order must lead with c4 even though it was last by RRF.
    """
    candidates = [_candidate(text=f"chunk {i}", rrf_score=1.0 - i * 0.1) for i in range(5)]
    # c4 best (3), then c1 (2), c3 (1), c0/c2 irrelevant (0).
    fake = _fake_with_ranking({0: 0, 1: 2, 2: 0, 3: 1, 4: 3})

    out = await rerank_candidates(fake, candidates, query="q", ctx=CTX, top_n=3)

    assert [c.text for c in out] == ["chunk 4", "chunk 1", "chunk 3"]
    assert len(out) == 3


async def test_rerank_respects_top_n_smaller_than_input() -> None:
    """``top_n`` caps the output length regardless of how many were graded."""
    candidates = [_candidate(text=f"chunk {i}", rrf_score=1.0 - i * 0.1) for i in range(5)]
    fake = _fake_with_ranking({0: 1, 1: 1, 2: 3, 3: 2, 4: 0})

    out = await rerank_candidates(fake, candidates, query="q", ctx=CTX, top_n=2)

    # c2 (3) then c3 (2).
    assert [c.text for c in out] == ["chunk 2", "chunk 3"]


async def test_rerank_scores_are_normalized_0_to_1() -> None:
    """The scored variant returns relevance as grade/3 in [0, 1] and the raw grade."""
    candidates = [_candidate(text=f"chunk {i}", rrf_score=1.0 - i * 0.1) for i in range(4)]
    fake = _fake_with_ranking({0: 3, 1: 2, 2: 1, 3: 0})

    scored = await rerank_candidates_with_scores(fake, candidates, query="q", ctx=CTX, top_n=4)

    by_text = {item.candidate.text: item for item in scored}
    assert by_text["chunk 0"].relevance == pytest.approx(1.0)
    assert by_text["chunk 0"].relevance_grade == 3
    assert by_text["chunk 1"].relevance == pytest.approx(2 / 3)
    assert by_text["chunk 2"].relevance == pytest.approx(1 / 3)
    assert by_text["chunk 3"].relevance == pytest.approx(0.0)
    assert by_text["chunk 3"].relevance_grade == 0


async def test_rerank_tie_break_is_rrf_score_descending() -> None:
    """Candidates with equal grades keep the original RRF (rrf_score desc) order."""
    # c0 and c1 both graded 3; c0 has the higher rrf_score so it must come first.
    candidates = [
        _candidate(text="high_rrf", rrf_score=0.9),
        _candidate(text="low_rrf", rrf_score=0.4),
        _candidate(text="loser", rrf_score=0.8),
    ]
    fake = _fake_with_ranking({0: 3, 1: 3, 2: 0})

    out = await rerank_candidates(fake, candidates, query="q", ctx=CTX, top_n=3)

    assert [c.text for c in out] == ["high_rrf", "low_rrf", "loser"]


# ---------------------------------------------------------------------------
# 2. Fallback on failure (no raise) — and retryable propagates.
# ---------------------------------------------------------------------------


async def test_rerank_falls_back_to_rrf_on_structured_output_error() -> None:
    """A StructuredOutputError on the rerank node → original-order top_n, no raise."""
    candidates = [_candidate(text=f"chunk {i}", rrf_score=1.0 - i * 0.1) for i in range(5)]
    fake = FakeLLMProvider(fail_with={RERANK_KEY: StructuredOutputError})

    out = await rerank_candidates(fake, candidates, query="q", ctx=CTX, top_n=3)

    # RRF order preserved (head slice), no exception.
    assert [c.text for c in out] == ["chunk 0", "chunk 1", "chunk 2"]


async def test_rerank_fallback_has_null_scores() -> None:
    """On fallback the scored variant returns relevance=None (so scores.rerank=null)."""
    candidates = [_candidate(text=f"chunk {i}", rrf_score=1.0 - i * 0.1) for i in range(5)]
    fake = FakeLLMProvider(fail_with={RERANK_KEY: StructuredOutputError})

    scored = await rerank_candidates_with_scores(fake, candidates, query="q", ctx=CTX, top_n=3)

    assert len(scored) == 3
    assert all(item.relevance is None for item in scored)
    assert all(item.relevance_grade is None for item in scored)


async def test_rerank_falls_back_on_terminal_error() -> None:
    """A terminal provider fault also degrades to the RRF cut (never breaks search)."""
    candidates = [_candidate(text=f"chunk {i}", rrf_score=1.0 - i * 0.1) for i in range(4)]
    fake = FakeLLMProvider(fail_with={RERANK_KEY: LLMTerminalError})

    out = await rerank_candidates(fake, candidates, query="q", ctx=CTX, top_n=2)

    assert [c.text for c in out] == ["chunk 0", "chunk 1"]


async def test_rerank_propagates_retryable_error() -> None:
    """A retryable fault is NOT swallowed — the caller owns retry/backoff."""
    candidates = [_candidate(text=f"chunk {i}", rrf_score=1.0 - i * 0.1) for i in range(4)]
    fake = FakeLLMProvider(fail_with={RERANK_KEY: LLMRetryableError})

    with pytest.raises(LLMRetryableError):
        await rerank_candidates(fake, candidates, query="q", ctx=CTX, top_n=2)


async def test_rerank_times_out_and_falls_back_to_rrf(monkeypatch: pytest.MonkeyPatch) -> None:
    """A rerank call that overruns the ~8s budget (§6.3.3) → RRF top_n, null scores, no raise.

    The fake's ``delays`` makes the ``search::rerank`` node block longer than a
    monkeypatched-tiny ``RERANK_TIMEOUT_S``, so the ``asyncio.timeout`` wrapping the
    call fires and the stage degrades to the original fused order — proving rerank is
    HARD-bounded and never exceeds the budget even if the model hangs.
    """
    candidates = [_candidate(text=f"chunk {i}", rrf_score=1.0 - i * 0.1) for i in range(5)]
    # Provide a valid ranking fixture too, so ONLY the timeout (not a missing
    # fixture / failure) could cause the fallback — the delay must outlast the budget.
    fake = _fake_with_ranking({0: 0, 1: 3, 2: 1, 3: 2, 4: 0}, delays={RERANK_KEY: 0.2})
    # Shrink the wall-clock bound far below the node's 0.2s delay.
    monkeypatch.setattr(rerank_mod, "RERANK_TIMEOUT_S", 0.01)

    scored = await rerank_candidates_with_scores(fake, candidates, query="q", ctx=CTX, top_n=3)

    # Fell back to the RRF head slice (NOT the grades, which would lead with chunk 1).
    assert [item.candidate.text for item in scored] == ["chunk 0", "chunk 1", "chunk 2"]
    assert all(item.relevance is None for item in scored)
    assert all(item.relevance_grade is None for item in scored)


# ---------------------------------------------------------------------------
# 3. Index robustness — out-of-range / duplicate / missing.
# ---------------------------------------------------------------------------


async def test_rerank_ignores_out_of_range_index() -> None:
    """An index past the candidate count is ignored (no crash, no phantom entry)."""
    candidates = [_candidate(text=f"chunk {i}", rrf_score=1.0 - i * 0.1) for i in range(3)]
    # Index 9 does not exist; c1 graded 3 should still win.
    fake = _fake_with_ranking({0: 1, 1: 3, 9: 3})

    out = await rerank_candidates(fake, candidates, query="q", ctx=CTX, top_n=3)

    assert [c.text for c in out] == ["chunk 1", "chunk 0", "chunk 2"]
    assert len(out) == 3  # exactly the real candidates, no phantom


async def test_rerank_missing_index_defaults_to_zero() -> None:
    """A candidate the model omits is graded 0 and sinks below graded ones."""
    candidates = [_candidate(text=f"chunk {i}", rrf_score=1.0 - i * 0.1) for i in range(4)]
    # Only c2 graded; c0/c1/c3 are omitted -> default 0, ordered by rrf among them.
    fake = _fake_with_ranking({2: 3})

    out = await rerank_candidates(fake, candidates, query="q", ctx=CTX, top_n=4)

    # c2 first (grade 3); the rest (grade 0) keep rrf order c0 > c1 > c3.
    assert [c.text for c in out] == ["chunk 2", "chunk 0", "chunk 1", "chunk 3"]


async def test_rerank_duplicate_index_keeps_first_grade() -> None:
    """A duplicated index keeps the FIRST grade and does not double-count."""
    candidates = [_candidate(text=f"chunk {i}", rrf_score=1.0 - i * 0.1) for i in range(3)]
    # c0 appears twice (first grade 3 wins over the later 0); c1 graded 1.
    payload = {
        "ranking": [
            {"candidate_index": 0, "relevance": 3},
            {"candidate_index": 1, "relevance": 1},
            {"candidate_index": 0, "relevance": 0},
        ]
    }
    fake = FakeLLMProvider(structured={"search::rerank": payload})

    scored = await rerank_candidates_with_scores(fake, candidates, query="q", ctx=CTX, top_n=3)

    by_text = {item.candidate.text: item for item in scored}
    assert by_text["chunk 0"].relevance_grade == 3  # first grade kept
    assert scored[0].candidate.text == "chunk 0"


# ---------------------------------------------------------------------------
# 4. The 24-in / 8-out contract.
# ---------------------------------------------------------------------------


async def test_rerank_24_in_8_out() -> None:
    """Feeding the full 24 fused candidates returns exactly 8 (the §6.3.2 contract)."""
    candidates = [_candidate(text=f"chunk {i}", rrf_score=1.0 - i * 0.01) for i in range(24)]
    # Grade them so the highest-graded 8 are a non-trivial subset (reverse-ish).
    grades = {i: (i % 4) for i in range(24)}
    fake = _fake_with_ranking(grades)

    out = await rerank_candidates(fake, candidates, query="q", ctx=CTX, top_n=RERANK_TOP_N)

    assert len(out) == 8
    assert RERANK_TOP_N == 8


async def test_rerank_default_top_n_is_8() -> None:
    """The default ``top_n`` is the §6.3.2 generation budget of 8."""
    candidates = [_candidate(text=f"chunk {i}", rrf_score=1.0 - i * 0.01) for i in range(24)]
    fake = _fake_with_ranking({i: 1 for i in range(24)})

    # No explicit top_n -> defaults to RERANK_TOP_N (8).
    out = await rerank_candidates(fake, candidates, query="q", ctx=CTX)

    assert len(out) == 8


# ---------------------------------------------------------------------------
# Feature flag: RERANK_ENABLED=false is a pass-through RRF cut (no LLM call).
# ---------------------------------------------------------------------------


async def test_rerank_disabled_is_passthrough_cut(monkeypatch: pytest.MonkeyPatch) -> None:
    """With RERANK_ENABLED off, rerank is a pure RRF cut to top_n — no provider call.

    The fake would raise FixtureNotFoundError if called for an un-fixtured node, so
    a clean pass-through proves no structured call was made.
    """
    candidates = [_candidate(text=f"chunk {i}", rrf_score=1.0 - i * 0.1) for i in range(5)]
    # A provider with NO rerank fixture: if rerank tried to call it, it would raise.
    fake = FakeLLMProvider(structured={})

    # Patch the settings the module reads so rerank_enabled is False.
    settings = rerank_mod.get_settings()
    monkeypatch.setattr(settings, "rerank_enabled", False)

    scored = await rerank_candidates_with_scores(fake, candidates, query="q", ctx=CTX, top_n=3)

    assert [item.candidate.text for item in scored] == ["chunk 0", "chunk 1", "chunk 2"]
    assert all(item.relevance is None for item in scored)


async def test_rerank_empty_candidates_returns_empty() -> None:
    """No candidates -> empty result, no provider call."""
    fake = FakeLLMProvider(structured={})
    out = await rerank_candidates(fake, [], query="q", ctx=CTX, top_n=8)
    assert out == []


# ---------------------------------------------------------------------------
# Telemetry: the rerank call is recorded with node='rerank'.
# ---------------------------------------------------------------------------


async def test_rerank_records_llm_call_on_rerank_node() -> None:
    """A successful rerank records exactly one llm_calls row attributed to 'rerank'."""
    candidates = [_candidate(text=f"chunk {i}", rrf_score=1.0 - i * 0.1) for i in range(3)]
    recorder = InMemoryLLMCallRecorder()
    fake = FakeLLMProvider(
        structured={"search::rerank": _ranking_payload({0: 1, 1: 3, 2: 2})},
        recorder=recorder,
    )

    await rerank_candidates(fake, candidates, query="q", ctx=CTX, top_n=8)

    assert len(recorder.records) == 1
    row = recorder.records[0]
    assert row.agent == "search"
    assert row.node == "rerank"
    assert row.model == "gpt-5-mini"


async def test_rerank_passes_explicit_max_tokens() -> None:
    """The rerank call sends an explicit (non-None) max_tokens budget (§6.3.3)."""
    candidates = [_candidate(text=f"chunk {i}", rrf_score=1.0 - i * 0.1) for i in range(3)]
    fake = _fake_with_ranking({0: 1, 1: 3, 2: 2})

    await rerank_candidates(fake, candidates, query="q", ctx=CTX, top_n=8)

    assert fake.max_tokens_seen[RERANK_KEY] is not None
    assert fake.max_tokens_seen[RERANK_KEY] == rerank_mod.RERANK_MAX_TOKENS


async def test_rerank_passes_reasoning_effort() -> None:
    """The rerank call passes ``reasoning_effort`` — the gpt-5 latency lever (P3.6).

    rerank is a judgment task, so it runs at a minimal reasoning budget
    (:data:`RERANK_REASONING_EFFORT` = ``"minimal"``) to keep the always-on
    research_agent rerank inside the NFR-3 chat budget (≤20s p95) AND under the 8s
    timeout bound. The fake captures the argument so we can assert the seam threads
    it to the provider; the value is asserted against the module constant so it
    tracks a re-tune of the lever.
    """
    candidates = [_candidate(text=f"chunk {i}", rrf_score=1.0 - i * 0.1) for i in range(3)]
    fake = _fake_with_ranking({0: 1, 1: 3, 2: 2})

    await rerank_candidates(fake, candidates, query="q", ctx=CTX, top_n=8)

    # The seam threads the configured latency lever through to the provider.
    assert fake.reasoning_effort_seen[RERANK_KEY] == rerank_mod.RERANK_REASONING_EFFORT
    assert rerank_mod.RERANK_REASONING_EFFORT == "minimal"


# ---------------------------------------------------------------------------
# Schema constraints — strict mode + the 0-3 rubric range.
# ---------------------------------------------------------------------------


def test_rerank_schema_rejects_out_of_range_relevance() -> None:
    """``relevance`` is constrained to the 0-3 rubric (4 is invalid)."""
    with pytest.raises(ValidationError):
        RerankScore(candidate_index=0, relevance=4)
    with pytest.raises(ValidationError):
        RerankScore(candidate_index=0, relevance=-1)


def test_rerank_schema_rejects_negative_index() -> None:
    """``candidate_index`` must be >= 0."""
    with pytest.raises(ValidationError):
        RerankScore(candidate_index=-1, relevance=2)


def test_rerank_schema_forbids_extra_keys() -> None:
    """Strict mode: extra keys are rejected (additionalProperties: false)."""
    with pytest.raises(ValidationError):
        RerankResult.model_validate({"ranking": [], "bogus": 1})


def test_rerank_result_defaults_to_empty_ranking() -> None:
    """An omitted ``ranking`` defaults to [] (a model that grades nothing)."""
    assert RerankResult().ranking == []
