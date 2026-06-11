"""Optional gpt-5-mini listwise reranking of the fused retrieval candidates (§6.3.3).

This is the ``rerank`` stage of the retrieval pipeline pinned by Section 6 (RAG
Architecture) §6.3 and Section 4 (Agent Architecture): ``retrieve`` hands the
fused **top 24** RRF candidates here, gpt-5-mini scores them *listwise* for
relevance to the (rewritten) query in one structured-output call, and the stage
keeps the **top 8** for generation — the 24-in / 8-out contract (§6.3.2). It is
the single function the ``research_agent`` ``rerank`` node calls (always-on) and
the one ``POST /api/v1/search`` calls when ``rerank=true`` (§7.4.4).

Why listwise via :meth:`LLMProvider.complete_structured` and not a local
cross-encoder (§6.3.3 decision): gpt-5-mini sees all 24 candidates *jointly*
(listwise beats pairwise for de-duplication / complementarity), needs zero new
infrastructure in the Compose stack, and emits the 0–3 relevance grades the
refusal policy (§6.5.3) reuses. The schema is the §6.3.3 strict ``json_schema``:
a ``ranking`` array of ``{candidate_index, relevance}`` with ``relevance`` an
integer on the 0–3 rubric (3 = directly answers, 2 = substantively relevant,
1 = topically adjacent, 0 = irrelevant). Candidates are presented 0-indexed and
each text is truncated to a per-candidate budget so all 24 fit gpt-5-mini's
context comfortably (§6.3.3 tradeoff: ~24 × 550 tokens ≈ 13k in).

**Fallback (rerank is an enhancement, never availability-critical — §6.3.3).**
A rerank failure MUST NOT break search/chat. If the call **exceeds its ~8s budget**
(:data:`RERANK_TIMEOUT_S`, §6.3.3), or the model raises a
:class:`StructuredOutputError` or :class:`LLMTerminalError` (refusal / parse /
truncation / permanent provider fault), or returns nothing usable, this module
logs a warning and falls back to the **RRF top_n** — the original fused order cut
to ``top_n``, with no rerank scores. The timeout is a hard wall-clock bound
(``asyncio.timeout``) so the always-on research_agent rerank node can never blow
the NFR-3 chat budget (≤20s p95), even if the model hangs. Index robustness:
returned indices that are out of range are ignored, duplicates keep their first
grade, and any candidate the model omits defaults to relevance 0 (so a partial
response still ranks every input). The final order is (relevance desc, then the
original ``rrf_score`` desc) so ties fall back to the fusion order.

Latency: the call passes ``reasoning_effort="minimal"``
(:data:`RERANK_REASONING_EFFORT`) — the gpt-5-family's dominant latency lever —
because grading candidates 0–3 is a judgment task, not deep reasoning; this keeps
the always-on rerank well inside the §6.3.3 / NFR-3 budget (P3.6) *and* under the
8s :data:`RERANK_TIMEOUT_S` bound so it does not perpetually fall back to RRF.

Retryable faults (:class:`LLMRetryableError`) are **not** swallowed here: the
caller (the search router / the P2.6 graph) owns retry/backoff and the HTTP
error mapping, exactly as for the embedding call. Only a timeout or a
terminal/structured failure — where a retry would not help — degrades to the RRF
cut.

This module imports no vendor SDK and no model-name literal: the model is
selected solely through :data:`~app.llm.models.ModelRole.RERANK`, which the
registry maps to gpt-5-mini (§3.7).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING

import structlog
from pydantic import BaseModel, ConfigDict, Field

from app.core.config import get_settings
from app.llm.models import ModelRole
from app.llm.provider import LLMTerminalError, StructuredOutputError

if TYPE_CHECKING:
    from app.llm.provider import LLMCallContext, LLMProvider
    from app.rag.retrieval import RetrievalCandidate

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Reranking parameters — Section 6 (RAG Architecture) §6.3 is the single owner.
# ---------------------------------------------------------------------------

#: Final candidate count after the rerank (or the RRF fallback cut) — the "8" in
#: the 24-in / 8-out contract (§6.3.2). Generation context ≈ 8 × 512 ≈ 4.1k tokens.
RERANK_TOP_N = 8

#: Per-candidate text budget (characters) when building the listwise prompt. The
#: §6.3.3 budget keeps the 24-candidate call well inside gpt-5-mini's context
#: (~24 × 550 tokens); the lead of a 512-token chunk carries the answer-bearing
#: signal a relevance grade needs. Truncated candidates get a trailing ellipsis.
PER_CANDIDATE_CHARS = 480

#: gpt-5-mini ``max_completion_tokens`` for the rerank call. Reasoning models
#: spend the budget on hidden reasoning *plus* the visible JSON; 24 ``{index,
#: relevance}`` objects are tiny, so the budget is sized for the reasoning step —
#: too small and ``.parse()`` raises ``LengthFinishReasonError`` (surfaced as a
#: :class:`StructuredOutputError`, which here falls back to the RRF cut).
RERANK_MAX_TOKENS = 4000

#: Wall-clock budget (seconds) for the single rerank LLM call, per §6.3.3 ("rerank
#: timeout (8s) ... falls back to the RRF top 8"). The call is wrapped in
#: ``asyncio.timeout(RERANK_TIMEOUT_S)`` so rerank is HARD-bounded at ~8s and the
#: always-on research_agent rerank node can never blow the NFR-3 chat budget
#: (≤20s p95) even if the model hangs. On expiry the stage degrades to the RRF cut
#: (rerank is an enhancement, never availability-critical). Module-level (not a
#: settings value) because §6.3.3 pins the figure and a test monkeypatches it to a
#: tiny value to exercise the timeout→RRF fallback deterministically (cf. the
#: worker's ``SOFT_DOC_BUDGET_SECONDS``).
RERANK_TIMEOUT_S = 8.0

#: ``reasoning_effort`` passed to the gpt-5-mini rerank call — the gpt-5-family's
#: dominant latency lever (§6.3.3 / P3.6). Reranking is a closed-vocabulary
#: *judgment* task (grade each candidate 0–3 against the query), not multi-step
#: reasoning, so the minimal tier fits. **"minimal" is chosen over "low" on live
#: evidence:** on the real 24-candidate listwise prompt (~13.9k chars), measured
#: gpt-5-mini wall-clock is ~17–18s at the model default, ~12s at ``"low"``, and
#: ~5–6s at ``"minimal"``. ``"low"`` (~12s) would exceed :data:`RERANK_TIMEOUT_S`
#: (8s) and trip the timeout→RRF fallback on EVERY query — so rerank would never
#: actually apply. ``"minimal"`` lands safely under the bound, so rerank both
#: succeeds and stays well inside the NFR-3 chat budget (≤20s p95). It is not
#: degenerate: on that prompt it still grades all 24 with a discriminating spread
#: (a sensible mix of 0/1/2/3, not all-equal), which is what the (relevance desc,
#: rrf_score desc) ordering and the §6.5.3 refusal policy need.
RERANK_REASONING_EFFORT = "minimal"

#: Highest relevance grade on the §6.3.3 rubric (3 = directly answers). Used to
#: normalize the integer grade to a 0–1 float for ``scores.rerank`` (§7.4.4).
_MAX_RELEVANCE = 3


def _rerank_enabled_default() -> bool:
    """Read the ``RERANK_ENABLED`` feature flag from settings (default ``True``).

    §6.3.3 pins ``RERANK_ENABLED`` as an env var read by the settings module,
    defaulting to ``true``. :class:`~app.core.config.Settings` exposes it as
    ``rerank_enabled``; this indirection keeps the flag readable without importing
    the settings object at call sites that only need the boolean.
    """
    return get_settings().rerank_enabled


#: Module-level convenience mirror of the feature flag for callers that want a
#: constant (§6.3.3). Computed once at import; the settings value is itself
#: ``lru_cache``-d, so this matches the configured value for the process.
RERANK_ENABLED = _rerank_enabled_default()


# ---------------------------------------------------------------------------
# Structured-output schema (§6.3.3 strict json_schema).
# ---------------------------------------------------------------------------


class _StrictModel(BaseModel):
    """Strict base: ``additionalProperties: false`` for OpenAI strict mode.

    Mirrors the ingestion schemas' ``_StrictModel`` — strict ``json_schema``
    forbids extra keys, and forbidding them at the pydantic layer too makes a
    drifting model/fixture fail loudly rather than silently.
    """

    model_config = ConfigDict(extra="forbid")


class RerankScore(_StrictModel):
    """One candidate's listwise relevance grade (§6.3.3).

    ``candidate_index`` is the **0-based** position of the candidate in the input
    list exactly as it was numbered in the prompt; ``relevance`` is the integer
    0–3 rubric grade (3 = directly answers the query, 2 = substantively relevant,
    1 = topically adjacent, 0 = irrelevant). The grades drive both the rerank
    ordering and the §6.5.3 refusal policy, so the rubric is closed and integral.
    """

    candidate_index: int = Field(
        ge=0,
        description="0-based index of the candidate in the numbered input list.",
    )
    relevance: int = Field(
        ge=0,
        le=_MAX_RELEVANCE,
        description=(
            "Relevance to the query on the 0-3 rubric: "
            "3=directly answers, 2=substantively relevant, 1=topically adjacent, 0=irrelevant."
        ),
    )


class RerankResult(_StrictModel):
    """``rerank`` structured output: a listwise grade per fused candidate (§6.3.3).

    ``ranking`` SHOULD contain exactly one :class:`RerankScore` per input
    candidate, but the consumer (:func:`rerank_candidates_with_scores`) is
    defensive: out-of-range indices are ignored and any omitted candidate defaults
    to relevance 0, so a model that returns fewer/more/duplicate entries never
    crashes the pipeline.
    """

    ranking: list[RerankScore] = Field(
        default_factory=list,
        description="One relevance grade per candidate, by 0-based candidate_index.",
    )


# ---------------------------------------------------------------------------
# Public result type.
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RerankedCandidate:
    """A fused candidate paired with its rerank relevance, post-ordering.

    ``candidate`` is the original :class:`~app.rag.retrieval.RetrievalCandidate`
    (unchanged); ``relevance`` is the 0–1 normalized rerank score (the integer
    0–3 grade divided by 3), or ``None`` when the rerank fell back to the RRF cut
    (so ``scores.rerank`` stays ``null`` for an un-reranked result, §7.4.4).
    ``relevance_grade`` is the raw 0–3 integer (``None`` on fallback) for the
    §6.5.3 refusal policy, which thresholds on the rubric grade, not the float.
    """

    candidate: RetrievalCandidate
    relevance: float | None
    relevance_grade: int | None


# ---------------------------------------------------------------------------
# Prompt construction.
# ---------------------------------------------------------------------------

RERANK_SYSTEM = (
    "You are a precise search-relevance judge for a market-intelligence corpus. "
    "You are given a user QUERY and a numbered list of candidate passages retrieved "
    "for it. Grade EACH candidate's relevance to the QUERY on this rubric:\n"
    "  3 = the passage directly answers the query;\n"
    "  2 = the passage is substantively relevant (strong supporting evidence);\n"
    "  1 = the passage is only topically adjacent;\n"
    "  0 = the passage is irrelevant.\n"
    "Judge ONLY by how well each passage answers the QUERY — never by passage length "
    "or position. Return one grade per candidate, using each candidate's exact 0-based "
    "index. Include every candidate index from 0 to the last; do not invent indices."
)


def _truncate(text: str, limit: int = PER_CANDIDATE_CHARS) -> str:
    """First ``limit`` chars of ``text`` (collapsed whitespace) + an ellipsis if cut."""
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[:limit].rstrip() + "…"


def _build_prompt(query: str, candidates: list[RetrievalCandidate]) -> str:
    """Render the listwise rerank user prompt: the query + the numbered candidates.

    Each candidate block carries its 0-based index plus the §6.3.3 display fields
    (title, section_path, truncated text) so the model has the document context a
    relevance grade needs without blowing the per-call token budget.
    """
    lines: list[str] = [f"QUERY: {query}", "", "CANDIDATES:"]
    for index, candidate in enumerate(candidates):
        section = candidate.section_path or "(none)"
        lines.append(
            f"[{index}] title: {candidate.title} | section: {section}\n{_truncate(candidate.text)}"
        )
    lines.append("")
    lines.append(
        "Grade every candidate above (indices 0.."
        f"{len(candidates) - 1}) on the 0-3 rubric, one grade per candidate."
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Core reranking.
# ---------------------------------------------------------------------------


def _rrf_fallback(candidates: list[RetrievalCandidate], *, top_n: int) -> list[RerankedCandidate]:
    """The RRF cut: original fused order's top ``top_n``, with no rerank scores.

    Used both when ``RERANK_ENABLED=false`` (a pass-through cut, §6.3.3) and as the
    automatic fallback on a rerank failure. ``candidates`` arrive RRF-descending
    from retrieval, so a plain head slice is the fused top_n; ``relevance`` is
    ``None`` so ``scores.rerank`` reads ``null`` for an un-reranked result.
    """
    return [
        RerankedCandidate(candidate=candidate, relevance=None, relevance_grade=None)
        for candidate in candidates[:top_n]
    ]


def _order_by_relevance(
    candidates: list[RetrievalCandidate],
    grades: dict[int, int],
    *,
    top_n: int,
) -> list[RerankedCandidate]:
    """Sort candidates by (relevance grade desc, original rrf_score desc); keep top_n.

    ``grades`` maps a 0-based candidate index to its integer 0–3 grade; any index
    not present defaults to 0 (a candidate the model omitted). The original list
    order is the RRF order, so ``rrf_score`` is the natural tie-break that falls
    back to the fusion ranking when grades tie. The relevance float on each result
    is the grade normalized to 0–1 (grade / 3).
    """
    indexed = list(enumerate(candidates))
    # Stable sort: primary key relevance grade desc, secondary rrf_score desc.
    indexed.sort(key=lambda pair: (grades.get(pair[0], 0), pair[1].rrf_score), reverse=True)
    result: list[RerankedCandidate] = []
    for index, candidate in indexed[:top_n]:
        grade = grades.get(index, 0)
        result.append(
            RerankedCandidate(
                candidate=candidate,
                relevance=grade / _MAX_RELEVANCE,
                relevance_grade=grade,
            )
        )
    return result


async def rerank_candidates_with_scores(
    provider: LLMProvider,
    candidates: list[RetrievalCandidate],
    *,
    query: str,
    ctx: LLMCallContext,
    top_n: int = RERANK_TOP_N,
) -> list[RerankedCandidate]:
    """Listwise-rerank ``candidates`` with gpt-5-mini; return the scored top ``top_n``.

    The scored variant of :func:`rerank_candidates`: each returned
    :class:`RerankedCandidate` carries its rerank relevance so the caller can
    populate ``scores.rerank`` (the search router) or thread grades into the
    refusal policy (the research_agent). Behavior:

    1. **Disabled / empty / already-small** — if ``RERANK_ENABLED`` is off via
       settings, or there are no candidates, this is a pass-through RRF cut to
       ``top_n`` (no LLM call). (A non-empty list still calls the model even if it
       is already ≤ ``top_n`` so the grades are produced for the refusal policy.)
    2. **Rerank** — builds the §6.3.3 listwise prompt (query + the 0-indexed,
       per-candidate-truncated candidates) and calls
       :meth:`LLMProvider.complete_structured` with :data:`ModelRole.RERANK`, the
       :class:`RerankResult` schema, and ``reasoning_effort="minimal"``
       (:data:`RERANK_REASONING_EFFORT`, the latency lever), under a
       :data:`RERANK_TIMEOUT_S` (~8s) ``asyncio.timeout`` wall-clock bound; then
       maps grades back by index and sorts by (relevance desc, ``rrf_score`` desc),
       keeping ``top_n``.
    3. **Fallback** — on **timeout** (:data:`RERANK_TIMEOUT_S` exceeded, §6.3.3) or
       on :class:`StructuredOutputError` / :class:`LLMTerminalError` (refusal /
       parse / truncation / permanent fault), logs ``rerank.fallback_rrf`` and
       returns the RRF top_n (no scores). A :class:`LLMRetryableError` that is not a
       timeout is **propagated** so the caller's retry/error mapping owns it (rerank
       does not retry).

    The call is attributed in ``llm_calls`` via ``ctx`` (``agent`` =
    ``'search'`` / ``'research_agent'``, ``node='rerank'``).
    """
    if not candidates or not get_settings().rerank_enabled:
        return _rrf_fallback(candidates, top_n=top_n)

    prompt = _build_prompt(query, candidates)
    try:
        # Hard ~8s wall-clock bound (§6.3.3): rerank is always-on for the
        # research_agent, so a hung call must never blow the NFR-3 chat budget
        # (≤20s p95) — on expiry asyncio.timeout cancels the call and raises
        # TimeoutError, which (below) degrades to the RRF cut. reasoning_effort
        # "minimal" is the gpt-5-mini latency lever for this judgment task (it
        # keeps the call ~5–6s, comfortably under this bound — see the constant).
        async with asyncio.timeout(RERANK_TIMEOUT_S):
            result = await provider.complete_structured(
                role=ModelRole.RERANK,
                system=RERANK_SYSTEM,
                prompt=prompt,
                schema=RerankResult,
                ctx=ctx,
                max_tokens=RERANK_MAX_TOKENS,
                reasoning_effort=RERANK_REASONING_EFFORT,
            )
    except TimeoutError:
        # Rerank exceeded its ~8s budget (§6.3.3). Reranking is an enhancement,
        # never availability-critical: bound the latency and fall back to the RRF
        # cut rather than stalling search/chat. Distinct from the retryable-error
        # path below — a timeout is the bound, not a transient fault to retry.
        await logger.awarning(
            "rerank.fallback_rrf",
            agent=ctx.agent,
            node=ctx.node,
            n_candidates=len(candidates),
            reason="timeout",
            timeout_s=RERANK_TIMEOUT_S,
        )
        return _rrf_fallback(candidates, top_n=top_n)
    except (StructuredOutputError, LLMTerminalError) as exc:
        # Rerank is an enhancement, never availability-critical (§6.3.3): a
        # refusal / parse / truncation / permanent fault degrades to the RRF cut
        # rather than failing the search/chat. A retryable fault is NOT caught
        # here — the caller owns retry/backoff and the HTTP error mapping.
        await logger.awarning(
            "rerank.fallback_rrf",
            agent=ctx.agent,
            node=ctx.node,
            n_candidates=len(candidates),
            reason="error",
            error=type(exc).__name__,
            detail=str(exc),
        )
        return _rrf_fallback(candidates, top_n=top_n)

    # Map grades back by index, defending against out-of-range / duplicate /
    # missing entries (index robustness, §6.3.3). First grade for an index wins;
    # out-of-range indices are ignored; omitted candidates default to 0 in
    # _order_by_relevance.
    n = len(candidates)
    grades: dict[int, int] = {}
    for score in result.ranking:
        if 0 <= score.candidate_index < n and score.candidate_index not in grades:
            grades[score.candidate_index] = score.relevance

    return _order_by_relevance(candidates, grades, top_n=top_n)


async def rerank_candidates(
    provider: LLMProvider,
    candidates: list[RetrievalCandidate],
    *,
    query: str,
    ctx: LLMCallContext,
    top_n: int = RERANK_TOP_N,
) -> list[RetrievalCandidate]:
    """Listwise-rerank ``candidates`` with gpt-5-mini; return the top ``top_n`` order.

    The §6.3 / §4 ``rerank`` seam: the ``research_agent`` ``rerank`` node calls
    this always-on, and ``POST /api/v1/search`` calls it when ``rerank=true``. It
    is a thin wrapper over :func:`rerank_candidates_with_scores` that drops the
    per-candidate scores and returns just the reordered
    :class:`~app.rag.retrieval.RetrievalCandidate` list — the 24-in / ≤8-out
    contract. Callers that also need the rerank relevance (to populate
    ``scores.rerank`` or feed the refusal policy) use the scored variant directly.

    On a rerank failure the result is the RRF top_n (the original fused order cut
    to ``top_n``) — see :func:`rerank_candidates_with_scores` for the full
    enabled / fallback / index-robustness contract.
    """
    scored = await rerank_candidates_with_scores(
        provider, candidates, query=query, ctx=ctx, top_n=top_n
    )
    return [item.candidate for item in scored]


__all__ = [
    "RERANK_ENABLED",
    "RERANK_TOP_N",
    "PER_CANDIDATE_CHARS",
    "RERANK_MAX_TOKENS",
    "RERANK_TIMEOUT_S",
    "RERANK_REASONING_EFFORT",
    "RERANK_SYSTEM",
    "RerankScore",
    "RerankResult",
    "RerankedCandidate",
    "rerank_candidates",
    "rerank_candidates_with_scores",
]
