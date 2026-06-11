"""``research_agent`` — the conversational RAG graph with citation verification (§4.2).

The trust-critical heart of the chat feature and the only agent invoked
synchronously by an API call. It answers analyst questions over the corpus with
*verified* citations, streamed token-by-token, and persists multi-turn state via
the LangGraph Postgres checkpointer keyed by ``thread_id = chat_sessions.id``.

Graph topology (§4.2)::

    START -> rewrite_query -> retrieve ──(refuse?)──> refuse ───────────────┐
                                  │ (have evidence)                          │
                                  v                                          │
                               rerank ──(refuse?)──> refuse ────────────────>┤
                                  │ (have relevant evidence)                 │
                                  v                                          │
                       generate_with_citations <───(regen, ≤1)───┐          │
                                  │                               │          │
                                  v                               │          │
                            verify_citations ──(unsupported &     │          │
                                  │            regen_count<1)──────┘          │
                                  │ (verified, or regen exhausted)           │
                                  v                                          v
                               persist <──────────────────────────────── persist
                                  │
                                  v
                                 END

The five spine nodes + a ``refuse`` terminal and a ``persist`` terminal:

- ``rewrite_query`` (gpt-5-mini, structured :class:`QueryRewrite`, ``reasoning_effort
  ="minimal"``): resolve pronouns/ellipsis from the checkpointed history into a
  standalone query and extract structured filters; resolve ``competitorNames`` →
  competitor ids (case-insensitive vs the ``competitors`` table) and ``topics`` →
  topic ids → :class:`~app.rag.retrieval.RetrievalFilters` (§6.3.4).
- ``retrieve`` (no LLM beyond the embedding): hybrid retrieval, the fused top-24
  candidates (§6.3 / P3.2).
- ``rerank`` (gpt-5-mini, ``reasoning_effort="minimal"``, always-on): listwise
  rerank to the top-8 with the §6.3.3 RRF/timeout fallback (P3.4).
- ``generate_with_citations`` (gpt-5, **streamed**, ``reasoning_effort="low"``):
  the §6.5.1 grounded answer with inline ``[n]`` markers + a QUOTES trailer of
  verbatim spans. Tokens stream to SSE via the LangGraph stream writer.
- ``verify_citations`` (gpt-5-mini, structured :class:`CitationVerificationResult`,
  ``reasoning_effort="low"``): **blocking** per-citation entailment check (§6.5.2).
  Any unsupported citation drives ONE regeneration of ``generate_with_citations``
  (``regen_count`` guard ≤1); after the single repair, still-unsupported sentences
  are flagged ``unverified`` rather than looping. Survivors are densely renumbered
  (:func:`~app.rag.citations.extract_and_renumber`) and the final citation list is
  built with the verbatim QUOTES spans.

Refusal (§6.5.3): a refusal gate after ``retrieve`` (empty fused candidates, or —
when rerank is disabled — best vector cosine < 0.30 with zero FTS hits) and after
``rerank`` (rerank enabled and no candidate graded relevance ≥ 2) routes to
``refuse``, which emits exactly ``"Not found in monitored sources."`` plus one
filter-widening suggestion and zero citations.

Streaming (§7.5.2): :func:`run_research` is an async generator yielding
:data:`ResearchEvent` tuples — ``('node', name)`` on each node entry, ``('token',
text)`` while generating, ``('citation', ResolvedCitation)`` after verification,
``('done', {...})`` terminal success, ``('error', {...})`` terminal failure — the
vocabulary P3.7 maps onto SSE. Token streaming flows through the LangGraph stream
writer (``get_stream_writer``) so the agent runs through the compiled, checkpointed
graph on a single execution path (the checkpointer therefore threads multi-turn
history for free) while tokens still surface live, not buffered.

This module is the ONLY agent module importing the LangGraph Postgres checkpointer
(via :mod:`app.agents.checkpointer`); it imports the provider ABC only — never
``openai`` — and no model-name literal (roles resolve to models inside the
provider via the registry), keeping the §3.7 lints confined.
"""

from __future__ import annotations

import re
import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Annotated, Any, TypedDict, cast

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from sqlalchemy import select

from app.agents.graph_utils import coerce_trace_id_to_uuid, node_handler
from app.agents.prompts import research as prompts
from app.agents.types import NodeError
from app.core.logging import get_logger
from app.llm.models import ModelRole
from app.llm.provider import LLMCallContext, LLMTerminalError, StructuredOutputError
from app.models.chat import ChatMessage
from app.models.competitor import Competitor
from app.rag.citations import (
    CitationDraft,
    extract_and_renumber,
    persist_citations,
)
from app.rag.rerank import RerankedCandidate, rerank_candidates_with_scores
from app.rag.retrieval import (
    RetrievalCandidate,
    RetrievalFilters,
    embed_and_search,
    max_vector_score,
)
from app.schemas.research import (
    CitationVerificationResult,
    QueryRewrite,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator

    from langgraph.checkpoint.base import BaseCheckpointSaver
    from langgraph.graph.state import CompiledStateGraph
    from sqlalchemy.ext.asyncio import AsyncSession

logger = get_logger(__name__)

AGENT_NAME = "research_agent"

# ---------------------------------------------------------------------------
# Tuned parameters (§4.2 / §6.5 / NFR-3). Each pins a decision the docstring and
# the module note justify.
# ---------------------------------------------------------------------------

#: ``reasoning_effort`` for ``rewrite_query`` (gpt-5-mini). Rewriting + filter
#: extraction is a light structured task; "minimal" keeps the first hop off the
#: NFR-3 critical path (the dominant latency lever for the gpt-5 family).
REWRITE_REASONING_EFFORT = "minimal"

#: ``reasoning_effort`` for ``generate_with_citations`` (gpt-5). Grounded synthesis
#: over already-reranked evidence blocks needs little hidden reasoning — the facts are
#: in front of the model and the task is to copy + cite them. A P3.6-fix live smoke
#: measured "minimal" at ~2.0–4.4s wall-clock for the representative two-block prompt
#: (vs ~7.4s for "low"), and the "minimal" answers were fully grounded: every factual
#: sentence carried a ``[n]`` marker and the QUOTES trailer copied spans verbatim from
#: the evidence with no invented facts. "minimal" also (a) leaves the whole completion
#: budget for visible tokens instead of hidden reasoning, so it almost never emits the
#: empty-answer-on-``finish_reason=length`` failure that motivated this fix, and (b)
#: keeps the turn comfortably inside the ≤20s NFR-3 chat budget. (An empty/truncated
#: generation is now caught by the provider's empty-stream guard AND the ``_generate
#: _impl`` backstop, surfaced as a terminal ``LLM_UPSTREAM_ERROR`` — never shipped as
#: a verified-empty answer.) "low"/"medium"/"high" cost wall-clock for no grounding
#: gain on this task.
GENERATE_REASONING_EFFORT = "minimal"

#: ``reasoning_effort`` for ``verify_citations`` (gpt-5-mini). Per-citation
#: entailment is a judgment task that "minimal" can under-reason (entailment ≠ topic
#: match); "low" gives the verifier enough to reject a plausible-but-unsupported
#: citation while staying small (≤8 short verdicts) and fast.
VERIFY_REASONING_EFFORT = "low"

#: ``max_completion_tokens`` for the structured rewrite/verify calls. Reasoning
#: models spend the budget on hidden reasoning + the visible JSON; both payloads are
#: tiny (a query + a few filters; ≤8 short verdicts) so the ceiling is sized for the
#: reasoning step — too small truncates the JSON → ``StructuredOutputError``.
STRUCTURED_MAX_TOKENS = 4000

#: ``max_completion_tokens`` for the streamed gpt-5 generation. A grounded chat
#: answer + its QUOTES trailer is a few hundred visible tokens; at
#: ``reasoning_effort="minimal"`` the hidden-reasoning draw is small, so the budget is
#: spent almost entirely on visible content. Raised from 1500 → 2500 in the P3.6 fix:
#: the old 1500 cap was the ROOT CAUSE of the empty-verified trust bug — at the
#: previous ``reasoning_effort="low"`` a first pass could spend the entire 1500 on
#: hidden reasoning and emit ZERO visible content (OpenAI ``finish_reason=length``),
#: which then shipped as an empty answer marked "verified". 2500 gives a comfortable
#: visible-token margin; the P3.6-fix smoke measured the representative grounded answer
#: + trailer at ~640 chars / a few hundred tokens (well under 2500) and ~2.0–4.4s
#: wall-clock at "minimal", so the raised cap costs no latency in practice while
#: removing the truncation cliff. It remains a ceiling, not a target — and an empty/
#: truncated generation now fails loudly (provider guard + ``_generate_impl`` backstop
#: → terminal ``LLM_UPSTREAM_ERROR``) rather than shipping a verified-empty answer.
GENERATE_MAX_TOKENS = 2500

#: §6.5.3 refusal threshold for the rerank-DISABLED arm: best vector cosine
#: similarity below this (AND zero FTS hits) refuses. Rerank is always-on for the
#: research_agent, so the primary refusal signal is the post-rerank grade gate
#: below; this guards the rerank-off configuration.
VECTOR_REFUSAL_THRESHOLD = 0.30

#: §6.5.3 / §6.3.3 grade at which a reranked candidate is "substantively relevant"
#: (the §6.3.3 rubric: 3 directly answers, 2 substantively relevant, 1 topically
#: adjacent, 0 irrelevant). Retained as the relevance notion; it is NO LONGER the
#: refusal threshold (see :data:`RERANK_REFUSAL_MIN_GRADE`).
MIN_RELEVANCE_GRADE = 2

#: §6.5.3 (P3.8 amendment) rerank refusal threshold. The post-rerank gate is now a
#: COARSE filter: the turn refuses HERE only when NO reranked candidate reaches even
#: this grade — i.e. every candidate is graded 0 (irrelevant). A topically-adjacent-
#: or-better candidate (grade ≥ 1) proceeds to generation, where the grounded prompt's
#: rule-3 refusal — flagged into ``verification.refused`` (§6.5.3) — makes the precise,
#: evidence-based refusal decision. Decoupling the refusal threshold from
#: ``MIN_RELEVANCE_GRADE`` (=2) stops the noisy ``reasoning_effort="minimal"`` reranker
#: from FALSE-refusing clearly-relevant docs it under-grades to 1 (P3.8 eval: 5/45
#: answerable competitor questions wrongly refused), while adversarial questions still
#: refuse at the generator because their evidence does not answer the question.
RERANK_REFUSAL_MIN_GRADE = 1

#: §6.5.2 step-4 repair-or-refuse threshold: if dropped (unsupported) factual
#: sentences exceed this fraction of factual sentences, the draft is discarded and
#: regenerated once; a second breach refuses. Applied only on the FIRST pass — after
#: the single repair, survivors are flagged ``unverified`` rather than refused, so a
#: partial answer still ships (availability for an interactive turn).
DROP_REFUSAL_FRACTION = 0.40

#: How many regenerations ``verify_citations`` may trigger (§4.2 single bounded
#: repair loop). One — then the still-unsupported sentences are flagged.
MAX_REGEN = 1

#: Up to this many follow-up questions on the ``done`` payload (§7.5.2). Composed
#: cheaply from the surviving citations' titles (no extra LLM call on the hot path).
MAX_SUGGESTED_QUESTIONS = 3

# A factual sentence carrying no marker is dropped (§6.5.2 step 3) UNLESS it is a
# pure transition under this many tokens (or the refusal phrase). Keeps short
# connective sentences ("Here is what I found:") from being treated as uncited facts.
_MIN_FACTUAL_SENTENCE_TOKENS = 8

_MARKER_RE = re.compile(r"\[(\d+)\]")
# Sentence splitter: split on ., !, ? followed by whitespace. Good enough for the
# §6.5.2 sentence-support check over short grounded answers (markers sit at
# sentence ends, so a split keeps each marker with its sentence).
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


# ---------------------------------------------------------------------------
# State schema (§4.2). Field names follow §4.2; value types are the typed value
# objects this codebase already defines (RetrievalCandidate / RerankedCandidate /
# CitationDraft / RetrievalFilters) rather than loose dicts.
# ---------------------------------------------------------------------------


class ResearchState(TypedDict, total=False):
    """The typed graph state threaded through every research_agent node (§4.2)."""

    # Identity.
    session_id: str  # chat_sessions.id == LangGraph thread_id
    user_id: str
    trace_id: str

    # Conversation (checkpointed history — the reducer appends each turn's messages).
    messages: Annotated[list[AnyMessage], add_messages]
    query: str  # the new user message (raw question text)

    # Retrieval pipeline.
    rewritten_query: str | None
    filters: RetrievalFilters | None
    candidates: list[RetrievalCandidate]  # fused top-24 (RRF)
    reranked: list[RerankedCandidate]  # top-8 after listwise rerank

    # Generation + verification.
    draft_answer: str | None  # user-visible draft (QUOTES trailer stripped)
    quotes: dict[int, str]  # marker -> verbatim span parsed from the QUOTES trailer
    citations: list[CitationDraft]  # FINAL densely-renumbered citations (post-verify)
    unverified_markers: list[int]  # original markers whose sentences ship as unverified
    regen_count: int  # repair attempts taken (≤ MAX_REGEN)
    verifier_feedback: bool  # inject the §6.5.2 "be stricter" suffix on this generate

    # Control / outcome.
    refusal: bool
    errors: list[NodeError]

    # Output payload (read back by run_research / persist).
    final_answer: str | None  # the persisted assistant content
    verification_status: str  # "verified" | "partial" (§7.5.2)
    dropped_sentences: int  # §6.4.3 verification.droppedSentences
    repaired_markers: int  # §6.4.3 verification.repairedMarkers
    message_id: str | None  # the persisted chat_messages.id
    finish_reason: str  # "stop" | "length" | "content_filter"
    suggested_questions: list[str]


# ---------------------------------------------------------------------------
# Event vocabulary emitted by run_research (mapped to SSE by P3.7, §7.5.2).
# ---------------------------------------------------------------------------

#: One event yielded by :func:`run_research`. The first element is the event name
#: (``node`` | ``token`` | ``restart`` | ``citation`` | ``usage`` | ``done`` |
#: ``error``); the payload type depends on the name (a node name str; a token str; a
#: ``restart`` dict; a :class:`ResolvedCitation`; a ``usage`` / ``done`` / ``error``
#: dict). P3.7 maps these onto the §7.5.2 SSE events.
ResearchEvent = tuple[str, Any]

# Custom stream-writer payload type keys (internal to this module). The generate
# node pushes these through ``get_stream_writer`` so they surface live on the
# graph's "custom" astream channel; run_research translates them to ResearchEvents.
_W_NODE = "node"
_W_TOKEN = "token"
_W_RESTART = "restart"


# ---------------------------------------------------------------------------
# Small helpers.
# ---------------------------------------------------------------------------


def _ctx(state: ResearchState, node: str) -> LLMCallContext:
    """Build the per-call attribution the provider records to ``llm_calls`` (§12)."""
    return LLMCallContext(trace_id=str(state["trace_id"]), agent=AGENT_NAME, node=node)


def _emit_node(node: str) -> None:
    """Push an on-entry ``node`` event to the live stream writer (best-effort).

    LangGraph's ``updates`` stream fires AFTER a node finishes; §7.5.2 wants a
    ``node`` event on ENTRY. Each node pushes this as its first action so
    run_research can surface node-entry in order. Outside a streaming run (plain
    ``ainvoke``) ``get_stream_writer`` returns a no-op, so this is harmless.
    """
    writer = get_stream_writer()
    writer({"type": _W_NODE, "node": node})


def _emit_restart() -> None:
    """Push a ``restart`` event to the live stream writer (best-effort, §7.5.2).

    Emitted by ``verify_citations`` immediately BEFORE it requests the single
    bounded citation repair, so the SSE client discards every ``token`` /
    ``citation`` it buffered and resets its draft before the regenerated
    ``generate_with_citations`` pass re-streams. Outside a streaming run (plain
    ``ainvoke``) ``get_stream_writer`` returns a no-op, so this is harmless.
    """
    writer = get_stream_writer()
    writer({"type": _W_RESTART, "reason": "citation_repair"})


def _history_text(messages: list[AnyMessage], *, limit: int = 6) -> str:
    """Render the last ``limit`` PRIOR turns as a transcript for ``rewrite_query``.

    §6.3.4 feeds "the last 6 messages" so the rewrite resolves pronouns/ellipsis. The
    CURRENT user turn is the trailing message (just appended to the checkpointed
    history by ``run_research``) and is passed separately as the question, so it is
    EXCLUDED here — only prior context is rendered, newest-relevant last. On the first
    turn of a session ``messages`` holds only the current turn, so this is empty.
    """
    conversational = [m for m in messages if isinstance(m, (HumanMessage, AIMessage))]
    # Drop the trailing current-turn message (a HumanMessage) so history is PRIOR only.
    prior = conversational[:-1] if conversational else []
    if not prior:
        return ""
    tail = prior[-limit:]
    lines: list[str] = []
    for m in tail:
        role = "User" if isinstance(m, HumanMessage) else "Assistant"
        content = m.content if isinstance(m.content, str) else str(m.content)
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def _parse_answer_and_quotes(raw: str) -> tuple[str, dict[int, str]]:
    """Split a generation into (user-visible answer, {marker: verbatim span}).

    The generator emits the answer prose, then a ``QUOTES:`` line, then one
    ``[n] <verbatim span>`` line per distinct marker (§6.5.1). The answer is
    everything BEFORE the FIRST ``QUOTES:`` header; everything from it onward is the
    trailer. Splitting on the *first* header (not the last) means a degenerate draft
    that emits a duplicate/extra trailer still yields a clean user-visible answer
    (the runaway repeated prose lands in the trailer region, not the answer). Each
    distinct ``[n]`` span is parsed across the whole trailer (first span per marker
    wins). A missing trailer yields the whole text as the answer with no quotes (the
    verify step then falls back to a chunk snippet). Robust to a refusal (empty
    trailer) and to the header appearing at string start.
    """
    header = prompts.QUOTES_TRAILER_HEADER
    # Match the header at line start (after a newline) OR at the very start of the
    # string (a pure refusal edge), taking the FIRST occurrence.
    match = re.search(rf"(?:^|\n){re.escape(header)}", raw)
    if match is None:
        return raw.strip(), {}
    answer = raw[: match.start()]
    trailer = raw[match.end() :]

    quotes: dict[int, str] = {}
    for line in trailer.splitlines():
        line = line.strip()
        if not line:
            continue
        m = _MARKER_RE.match(line)
        if m is None:
            continue
        marker = int(m.group(1))
        span = line[m.end() :].strip()
        if span and marker not in quotes:
            quotes[marker] = span
    return answer.strip(), quotes


def _normalize_for_quote(text: str) -> str:
    """Normalize text for the §6.5.2 verbatim-quote substring check.

    Unicode NFC, collapse whitespace runs to single spaces, strip common markdown
    emphasis characters (``*`` ``_`` `` ` ``). Case is preserved (the spec compares
    case-sensitively post-normalization).
    """
    import unicodedata

    normalized = unicodedata.normalize("NFC", text)
    normalized = re.sub(r"[*_`]", "", normalized)
    return " ".join(normalized.split())


def _quote_supported_verbatim(quote: str, chunk_text: str) -> bool:
    """True iff ``quote`` is a verbatim substring of ``chunk_text`` (post-normalize).

    The §6.5.2 step-2 mechanical check that backstops the LLM entailment verdict: a
    citation's verbatim span must actually occur in the cited chunk. An empty quote
    fails (the generator must supply one for a real citation).
    """
    if not quote:
        return False
    return _normalize_for_quote(quote) in _normalize_for_quote(chunk_text)


def _split_sentences(answer: str) -> list[str]:
    """Split ``answer`` into sentences for the §6.5.2 sentence-support check."""
    parts = [s.strip() for s in _SENTENCE_SPLIT_RE.split(answer.strip())]
    return [s for s in parts if s]


def _is_factual_sentence(sentence: str) -> bool:
    """Whether a sentence is a factual claim subject to the marker requirement.

    §6.5.2 step 3: a factual sentence is one that is NOT the refusal phrase and not a
    pure short transition (< :data:`_MIN_FACTUAL_SENTENCE_TOKENS` tokens with no
    marker). Sentences that already carry a marker are factual by construction.
    """
    if prompts.REFUSAL_PHRASE in sentence:
        return False
    if _MARKER_RE.search(sentence):
        return True
    return len(sentence.split()) >= _MIN_FACTUAL_SENTENCE_TOKENS


# ---------------------------------------------------------------------------
# Filter resolution (§6.3.4): QueryRewrite -> RetrievalFilters.
# ---------------------------------------------------------------------------


async def _resolve_filters(session: AsyncSession, rewrite: QueryRewrite) -> RetrievalFilters:
    """Resolve a :class:`QueryRewrite` into :class:`RetrievalFilters` ids (§6.3.4).

    - ``competitor_names`` → ``competitor_ids`` by case-insensitive match against the
      ``competitors`` table (name + each alias). Unmatched names are dropped from the
      filter (they stay in ``standalone_query`` text, set by the caller).
    - ``topics`` → ``topic_ids`` by case-insensitive name match against the seeded
      ``topics`` taxonomy. A topic name not seeded is dropped.
    - ``date_from`` / ``date_to`` → parsed to ``datetime`` (UTC); unparseable dropped.
    - ``doc_types`` → passed through as the closed-enum tuple.

    Returns ``RetrievalFilters`` with ``None`` (not ``()``) for any filter with no
    resolved values, so an empty/unmatched filter disables that dimension rather than
    starving both retrieval arms (per the ``RetrievalFilters`` empty-tuple hazard).
    """
    # competitor_names -> ids (lowercased name + aliases).
    competitor_ids: tuple[uuid.UUID, ...] | None = None
    if rewrite.competitor_names:
        wanted = {n.strip().lower() for n in rewrite.competitor_names if n.strip()}
        if wanted:
            rows = (await session.execute(select(Competitor))).scalars().all()
            matched: list[uuid.UUID] = []
            for comp in rows:
                keys = {comp.name.strip().lower(), *(a.strip().lower() for a in comp.aliases or [])}
                if keys & wanted:
                    matched.append(comp.id)
            competitor_ids = tuple(matched) or None

    # doc_type / topic auto-extraction is DISABLED for the chat rewrite (§6.3.4 P3.8
    # amendment). These are HARD pre-filters, but the rewrite LLM infers them
    # NON-DETERMINISTICALLY from natural-language questions that never asked for them —
    # e.g. a "What did X launch called Y?" question intermittently gets a
    # doc_type=product_launch filter that EXCLUDES the gold doc when the launch was
    # actually announced in a news_article (P3.8 eval: false refusals that flipped
    # run-to-run). Tightening prompt wording is whack-a-mole against that
    # non-determinism, and unfiltered recall@10 is 1.00 (the gold doc is always
    # reachable), so retrieval keeps only the RELIABLE auto filters — competitor
    # (well-tagged after the P2.9 backfill) and explicit date windows — and lets
    # semantic retrieval + rerank handle doc-type / topic relevance. Explicit
    # user-set UI doc_type/topic filters (Phase 5) flow through the API as
    # RetrievalFilters directly, not via this rewrite, so they are unaffected.
    return RetrievalFilters(
        doc_types=None,
        competitor_ids=competitor_ids,
        topic_ids=None,
        date_from=_parse_iso_datetime(rewrite.date_from),
        date_to=_parse_iso_datetime(rewrite.date_to),
    )


def _parse_iso_datetime(value: str | None) -> datetime | None:
    """Parse an ISO-8601 date/datetime to a UTC ``datetime``; ``None`` if unparseable.

    Accepts a bare date (``2026-03-01``) or a full timestamp; a trailing ``Z`` is
    normalized to ``+00:00``. A naive result is stamped UTC (the corpus stores
    ``published_at`` in UTC). Unparseable input drops the bound rather than failing.
    """
    if not value:
        return None
    text = value.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        try:
            dt = datetime.fromisoformat(text[:10])  # bare date fallback
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt


# ---------------------------------------------------------------------------
# Evidence rendering (§6.4.1): the 1-indexed numbered evidence blocks.
# ---------------------------------------------------------------------------


def _render_evidence(reranked: list[RerankedCandidate]) -> str:
    """Render the reranked candidates as 1-indexed evidence blocks (§6.4.1).

    Each block is ``[n] (header line)`` + the BARE chunk text — the generator cites
    ``[n]`` and copies verbatim spans from the bare text (which is what
    ``document_chunks.text`` stores and what verify checks against, §6.4.1). Marker
    ``n`` is 1-based and maps to ``reranked[n-1]``.
    """
    blocks: list[str] = []
    for i, item in enumerate(reranked, start=1):
        c = item.candidate
        published = c.published_at.date().isoformat() if c.published_at else "?"
        section = c.section_path or "(none)"
        header = f'[{i}] ("{c.title}", {c.doc_type}, {published}, {section})'
        blocks.append(f"{header}\n{c.text}")
    return "\n\n".join(blocks)


def _suggestion_for_empty(filters: RetrievalFilters | None) -> str:
    """The one-sentence refusal suggestion naming the narrowest applied filter (§6.5.3).

    §6.5.3: when the fused list is empty after filters, the suggestion names the
    filter most likely responsible. Heuristic narrowest-first: a date window, then a
    competitor filter, then a doc_type filter; otherwise a generic widen.
    """
    if filters is not None:
        if filters.date_from is not None or filters.date_to is not None:
            return "Try widening the date range."
        if filters.competitor_ids:
            return "Try removing the competitor filter or naming a different company."
        if filters.doc_types:
            return "Try removing the document-type filter."
    return "Try rephrasing the question or broadening the date range."


# ---------------------------------------------------------------------------
# Node implementations (module-level so they are unit-reachable and shared by the
# graph factory). Each is a plain (state) -> partial-state coroutine; the factory
# wraps them with node_handler (retry/backoff + timing/logging).
# ---------------------------------------------------------------------------


async def _rewrite_query_impl(
    provider: Any, session: AsyncSession, state: ResearchState
) -> dict[str, Any]:
    """gpt-5-mini structured rewrite + filter resolution (§6.3.4)."""
    _emit_node("rewrite_query")
    question = state["query"]
    history = _history_text(state.get("messages", []))
    user_prompt = (
        f"CONVERSATION HISTORY (oldest to newest; may be empty):\n{history or '(none)'}\n\n"
        f"NEW USER MESSAGE:\n{question}"
    )
    rewrite = await provider.complete_structured(
        role=ModelRole.RERANK,  # gpt-5-mini (the §4.2 model for rewrite/rerank/verify)
        system=prompts.REWRITE_QUERY_SYSTEM,
        prompt=user_prompt,
        schema=QueryRewrite,
        ctx=_ctx(state, "rewrite_query"),
        max_tokens=STRUCTURED_MAX_TOKENS,
        reasoning_effort=REWRITE_REASONING_EFFORT,
    )
    standalone = rewrite.standalone_query.strip() or question
    filters = await _resolve_filters(session, rewrite)
    return {"rewritten_query": standalone, "filters": filters}


async def _retrieve_impl(
    provider: Any, session: AsyncSession, state: ResearchState
) -> dict[str, Any]:
    """Hybrid retrieval: the fused top-24 candidates (§6.3 / P3.2)."""
    _emit_node("retrieve")
    query = state.get("rewritten_query") or state["query"]
    candidates = await embed_and_search(
        provider,
        session,
        query_text=query,
        ctx=_ctx(state, "retrieve"),
        filters=state.get("filters"),
    )
    return {"candidates": candidates}


async def _rerank_impl(
    provider: Any, session: AsyncSession, state: ResearchState
) -> dict[str, Any]:
    """Listwise rerank to the top-8, always-on (§6.3.3 / P3.4)."""
    _emit_node("rerank")
    query = state.get("rewritten_query") or state["query"]
    candidates = state.get("candidates", [])
    reranked = await rerank_candidates_with_scores(
        provider,
        candidates,
        query=query,
        ctx=_ctx(state, "rerank"),
    )
    return {"reranked": reranked}


async def _generate_impl(
    provider: Any, session: AsyncSession, state: ResearchState
) -> dict[str, Any]:
    """Streamed gpt-5 grounded generation with citations (§6.5.1).

    Streams the answer via :meth:`LLMProvider.complete_stream`, pushing each delta to
    the LangGraph stream writer (surfaced live as SSE ``token`` events, §7.5.2) while
    accumulating the full text. Parses the QUOTES trailer out of the accumulated text
    into ``{marker: verbatim span}`` and stores the user-visible answer (trailer
    stripped). On a repair pass (``verifier_feedback``) the §6.5.2 "be stricter"
    suffix is appended to the prompt. ``regen_count`` is incremented here so the
    verify→generate edge is bounded.
    """
    _emit_node("generate_with_citations")
    reranked = state.get("reranked", [])
    evidence = _render_evidence(reranked)
    user_prompt = prompts.build_generation_prompt(state["query"], evidence)
    if state.get("verifier_feedback"):
        user_prompt += prompts.build_regeneration_suffix()

    writer = get_stream_writer()
    chunks: list[str] = []
    async for delta in provider.complete_stream(
        role=ModelRole.SYNTHESIS,  # gpt-5 (the §4 "RAG answers" strong-model role)
        system=prompts.GROUNDED_ANSWER_SYSTEM,
        prompt=user_prompt,
        ctx=_ctx(state, "generate_with_citations"),
        max_tokens=GENERATE_MAX_TOKENS,
        reasoning_effort=GENERATE_REASONING_EFFORT,
    ):
        chunks.append(delta)
        # Stream tokens live (the user-visible answer; the QUOTES trailer is parsed
        # out below and never shown). We stream raw deltas as they arrive — the
        # trailer's tokens are a tiny tail; P3.7's SSE consumer renders the answer
        # and the agent's final payload carries the authoritative trailer-stripped
        # content, so a few trailing trailer tokens on the wire are cosmetically
        # harmless and replaced by the persisted message.
        writer({"type": _W_TOKEN, "delta": delta})

    raw = "".join(chunks)
    answer, quotes = _parse_answer_and_quotes(raw)
    # Backstop (provider-agnostic): NEVER finalize an empty answer. If no visible
    # answer survived — whether the model emitted no content at all (e.g. it spent its
    # budget on hidden reasoning) or emitted only a QUOTES trailer with no prose (so
    # ``_parse_answer_and_quotes`` returns ``answer=""``) — fail FAST as a terminal
    # upstream error rather than shipping an empty answer marked "verified" or lying
    # with the refusal phrase. We have no access to ``finish_reason`` here, so this is
    # deliberately finish_reason-agnostic. The rerank grade gate (≥2) already passed
    # here, so monitored sources DO exist — "Not found in monitored sources." would be
    # false; an empty generation is an upstream MODEL failure. LLMTerminalError →
    # run_research's except → SSE ``error`` event (LLM_UPSTREAM_ERROR via _error_code),
    # no retry storm. This also catches the FakeLLMProvider empty-completion case (the
    # fake does not raise at provider level) and is defense-in-depth for the real
    # provider's own empty-stream guard. Because empty now always raises BEFORE
    # _finalize/_verify, every finalized turn has a real non-empty answer, so their
    # hardcoded finish_reason="stop" is truthful.
    if not answer.strip():
        raise LLMTerminalError(
            "generate_with_citations produced no visible answer (empty generation or "
            f"quotes-trailer-only) — agent={AGENT_NAME} node=generate_with_citations"
        )
    # ``regen_count`` is NOT touched here — it counts *repairs* (§4.2 single bounded
    # repair) and is incremented by verify_citations when it requests one, so the
    # initial generation is repair 0. Clear the feedback flag so a later (non-repair)
    # generate is plain.
    return {
        "draft_answer": answer,
        "quotes": quotes,
        "verifier_feedback": False,
    }


async def _verify_impl(
    provider: Any, session: AsyncSession, state: ResearchState
) -> dict[str, Any]:
    """Blocking per-citation entailment check + regen / unverified decision (§6.5.2).

    Steps (§6.5.2):
    1. Parse the draft's distinct markers; markers outside ``[1..len(reranked)]`` are
       stripped (``repaired_markers``).
    2. For each in-range marker, the citation is *supported* iff BOTH the verbatim
       quote occurs in the cited chunk (step 2) AND the gpt-5-mini entailment verdict
       says supported (step 3). A marker with no verdict fails closed.
    3. Sentence-support: a factual sentence whose every marker was invalidated — or a
       factual sentence with no marker — is dropped (``dropped_sentences``).
    4. Repair-or-flag: if dropped sentences exceed :data:`DROP_REFUSAL_FRACTION` of
       factual sentences AND no repair has run yet, request ONE regeneration. After
       the single repair (or below threshold), the still-unsupported sentences are
       flagged ``unverified`` in place (their markers stripped from the citation list)
       rather than looping — availability for an interactive turn.
    5. Survivors are densely renumbered (:func:`extract_and_renumber`) and the final
       citation list is built with verbatim QUOTES spans.

    Returns either a regen request (``{"verifier_feedback": True}`` → the conditional
    edge re-enters generate) or the final answer/citations/verification payload.
    """
    _emit_node("verify_citations")
    reranked = state.get("reranked", [])
    draft = state.get("draft_answer") or ""
    quotes = state.get("quotes", {})
    n_blocks = len(reranked)

    # -- step 1: distinct in-range markers; count out-of-range as repaired.
    all_markers = [int(m.group(1)) for m in _MARKER_RE.finditer(draft)]
    distinct = sorted(set(all_markers))
    in_range = [m for m in distinct if 1 <= m <= n_blocks]
    repaired_markers = len([m for m in distinct if m not in in_range])

    # -- LLM entailment verdicts over the in-range markers (only if any exist).
    verdicts: dict[int, bool] = {}
    if in_range:
        evidence = _render_evidence(reranked)
        try:
            result = await provider.complete_structured(
                role=ModelRole.RERANK,  # gpt-5-mini
                system=prompts.VERIFY_CITATIONS_SYSTEM,
                prompt=prompts.build_verification_prompt(draft, evidence),
                schema=CitationVerificationResult,
                ctx=_ctx(state, "verify_citations"),
                max_tokens=STRUCTURED_MAX_TOKENS,
                reasoning_effort=VERIFY_REASONING_EFFORT,
            )
            for check in result.checks:
                if check.marker in in_range and check.marker not in verdicts:
                    verdicts[check.marker] = check.supported
        except StructuredOutputError as exc:
            # §4.2 partial-success: if verify itself fails, do NOT block availability.
            # Treat verdicts as unavailable → fall through to flag (no regen storm),
            # so the answer ships as "partial". Logged for the trace.
            logger.warning("research_agent.verify_failed", node="verify_citations", error=str(exc))

    # -- step 2+3: a marker is supported iff verbatim-quote check AND entailment pass.
    supported_markers: set[int] = set()
    for marker in in_range:
        cand = reranked[marker - 1].candidate
        quote = quotes.get(marker, "")
        quote_ok = _quote_supported_verbatim(quote, cand.text)
        entail_ok = verdicts.get(marker, False)
        if quote_ok and entail_ok:
            supported_markers.add(marker)

    # -- step 3: sentence-support — drop factual sentences with no surviving marker.
    # Track kept sentences by INDEX (robust; string identity is not reliable).
    sentences = _split_sentences(draft)
    factual = [s for s in sentences if _is_factual_sentence(s)]
    kept_indices: set[int] = set()
    dropped = 0
    unverified_sentence_markers: set[int] = set()
    for i, sentence in enumerate(sentences):
        s_markers = [int(m.group(1)) for m in _MARKER_RE.finditer(sentence)]
        if not _is_factual_sentence(sentence):
            kept_indices.add(i)  # non-factual (transition / refusal) sentences stay.
            continue
        sentence_supported = any(m in supported_markers for m in s_markers)
        if sentence_supported:
            kept_indices.add(i)
        else:
            dropped += 1
            unverified_sentence_markers.update(m for m in s_markers if 1 <= m <= n_blocks)

    # -- step 4: repair-or-flag.
    factual_count = max(len(factual), 1)
    over_threshold = dropped / factual_count > DROP_REFUSAL_FRACTION
    can_regen = state.get("regen_count", 0) < MAX_REGEN
    if over_threshold and can_regen:
        # Single bounded repair (§4.2): re-enter generate with the stricter suffix and
        # COUNT this repair (regen_count -> 1) so the second verify cannot loop. Do NOT
        # finalize anything yet (the regenerated draft replaces this one). Emit the
        # ``restart`` SSE signal FIRST (§7.5.2): the client discards the buffered draft
        # before the regenerated node/token events arrive. Emitted only here — i.e.
        # only when a repair is actually requested — so it fires at most once per turn.
        _emit_restart()
        return {
            "verifier_feedback": True,
            "regen_count": state.get("regen_count", 0) + 1,
            "repaired_markers": repaired_markers,
        }

    # After the (single) repair OR below threshold: FLAG still-unsupported sentences
    # as unverified rather than looping. Keep them in the answer but annotate, and
    # exclude their markers from the citation list (we never ship an unverified-but-
    # -unflagged citation — the §6.5 blocking guarantee).
    final_answer, citations, verification_status, suggested = _finalize(
        draft=draft,
        kept_indices=kept_indices,
        sentences=sentences,
        supported_markers=supported_markers,
        reranked=reranked,
        quotes=quotes,
        dropped=dropped,
    )
    # A GENERATOR-emitted refusal (grounded prompt rule 3) ships through this path —
    # not the graph ``refuse`` node — so flag ``refusal`` from the final text too, so
    # ``verification.refused`` is true for EVERY refusal regardless of path (§6.5.3:
    # refusal frequency must be queryable). The eval's refusal-correctness check reads
    # this flag, and a generator refusal carries no citations.
    is_refusal = final_answer.strip().startswith(prompts.REFUSAL_PHRASE)
    return {
        "draft_answer": final_answer,
        "final_answer": final_answer,
        "citations": citations,
        "unverified_markers": sorted(unverified_sentence_markers - supported_markers),
        "verification_status": verification_status,
        "dropped_sentences": dropped,
        "repaired_markers": repaired_markers,
        "suggested_questions": suggested,
        "finish_reason": "stop",
        "refusal": is_refusal,
    }


def _finalize(
    *,
    draft: str,
    kept_indices: set[int],
    sentences: list[str],
    supported_markers: set[int],
    reranked: list[RerankedCandidate],
    quotes: dict[int, str],
    dropped: int,
) -> tuple[str, list[CitationDraft], str, list[str]]:
    """Assemble the final answer + densely-renumbered citations (§6.5.2 step 5).

    Builds the user-visible answer from the kept sentences, annotates unverified
    sentences in place (the dropped factual sentences are tagged rather than removed,
    so the answer still conveys them but never as a verified citation), runs
    :func:`extract_and_renumber` over the SUPPORTED markers only to produce the dense
    citation list, and overwrites each survivor's quote with its verbatim QUOTES span.
    ``verificationStatus`` is ``"verified"`` when nothing was dropped, else
    ``"partial"`` (§7.5.2).
    """
    # Rebuild the answer: keep supported sentences verbatim; for dropped factual
    # sentences, strip their (now-invalid) markers and tag them so the UI shows the
    # claim is unverified rather than silently dropping content.
    rebuilt: list[str] = []
    for i, sentence in enumerate(sentences):
        if i in kept_indices:
            rebuilt.append(sentence)
        else:
            stripped = _MARKER_RE.sub("", sentence).strip()
            if stripped:
                rebuilt.append(f"{stripped} [unverified]")
    answer = " ".join(rebuilt).strip() or draft

    # Dense renumber over SUPPORTED markers only. extract_and_renumber maps marker n
    # -> reranked[n-1] and renumbers the survivors densely; feed it an answer whose
    # only remaining markers are supported ones.
    supported_only = _strip_unsupported_markers(answer, supported_markers)
    rewritten, drafts = extract_and_renumber(supported_only, [item.candidate for item in reranked])

    # Overwrite each citation's quote with the verbatim QUOTES span for its ORIGINAL
    # marker (extract_and_renumber defaulted it to a chunk snippet). Map the dense
    # citation back to its original marker via the candidate's chunk_id.
    chunk_to_orig: dict[uuid.UUID, int] = {}
    for marker in supported_markers:
        chunk_to_orig.setdefault(reranked[marker - 1].candidate.chunk_id, marker)
    final_citations: list[CitationDraft] = []
    for d in drafts:
        orig = chunk_to_orig.get(d.chunk_id)
        quote = quotes.get(orig, "") if orig is not None else ""
        final_citations.append(
            CitationDraft(
                marker=d.marker,
                chunk_id=d.chunk_id,
                document_id=d.document_id,
                quote=quote or d.quote,
            )
        )

    status = "verified" if dropped == 0 else "partial"
    suggested = _suggested_questions(reranked, supported_markers)
    return rewritten, final_citations, status, suggested


def _strip_unsupported_markers(answer: str, supported: set[int]) -> str:
    """Remove every ``[n]`` whose ``n`` is not in ``supported`` from ``answer``.

    Leaves the supported markers in place so :func:`extract_and_renumber` (which maps
    by original marker) renumbers exactly the survivors densely.
    """

    def _replace(m: re.Match[str]) -> str:
        return m.group(0) if int(m.group(1)) in supported else ""

    return _MARKER_RE.sub(_replace, answer)


def _suggested_questions(reranked: list[RerankedCandidate], supported: set[int]) -> list[str]:
    """Compose up to :data:`MAX_SUGGESTED_QUESTIONS` follow-ups from cited titles.

    A cheap, no-extra-LLM-call heuristic for the §7.5.2 ``suggestedQuestions`` (the
    gpt-5-mini side call named in §7.5.2 is a P3.7 nicety; on the hot path we derive
    plausible follow-ups from the distinct cited document titles). Empty when nothing
    was cited (e.g. a refusal).
    """
    titles: list[str] = []
    seen: set[str] = set()
    for marker in sorted(supported):
        title = reranked[marker - 1].candidate.title
        if title and title not in seen:
            seen.add(title)
            titles.append(title)
    return [f'Tell me more about "{t}".' for t in titles[:MAX_SUGGESTED_QUESTIONS]]


async def _refuse_impl(
    provider: Any, session: AsyncSession, state: ResearchState
) -> dict[str, Any]:
    """Emit the §6.5.3 refusal: the exact phrase + one suggestion, zero citations."""
    suggestion = _suggestion_for_empty(state.get("filters"))
    answer = f"{prompts.REFUSAL_PHRASE} {suggestion}"
    # Clear the bulky ephemeral channels here too (refuse → persist). See _persist_impl
    # for the WHY: candidates / reranked carry full chunk text and pickle-fallback bloat
    # the persisted checkpoint; emptying them keeps the refusal turn's checkpoint small.
    return {
        "refusal": True,
        "draft_answer": answer,
        "final_answer": answer,
        "citations": [],
        "unverified_markers": [],
        "verification_status": "verified",  # a refusal is a verified (no-citation) turn
        "dropped_sentences": 0,
        "repaired_markers": 0,
        "suggested_questions": [],
        "finish_reason": "stop",
        "candidates": [],
        "reranked": [],
        "filters": None,
        "quotes": {},
    }


async def _persist_impl(
    provider: Any, session: AsyncSession, state: ResearchState
) -> dict[str, Any]:
    """Write the assistant ``chat_messages`` row + the verified ``citations`` rows.

    The §4.2 ``persist_turn``: inserts the assistant message (content = the final,
    verified answer; ``retrieval_meta`` carries the verification object) and one
    ``citations`` row per surviving marker via P3.5's
    :func:`~app.rag.citations.persist_citations`. Appends the assistant turn to the
    checkpointed ``messages`` so the next turn's ``rewrite_query`` sees it. The caller
    owns the transaction boundary (run_research commits); this only flushes.
    """
    answer = state.get("final_answer") or state.get("draft_answer") or ""
    citations = state.get("citations", [])
    verification = {
        "droppedSentences": state.get("dropped_sentences", 0),
        "repairedMarkers": state.get("repaired_markers", 0),
        "refused": bool(state.get("refusal", False)),
        "unverifiedMarkers": state.get("unverified_markers", []),
        "verificationStatus": state.get("verification_status", "verified"),
    }
    message = ChatMessage(
        session_id=uuid.UUID(state["session_id"]),
        role="assistant",
        content=answer,
        retrieval_meta=verification,
    )
    session.add(message)
    await session.flush()  # assign message.id

    await persist_citations(session, message.id, citations)

    # Thread the assistant turn into the checkpointed history, AND clear the bulky
    # ephemeral channels so the FINAL persisted checkpoint for this thread stays small.
    # WHY: the LangGraph Postgres checkpointer serializes the WHOLE state per thread,
    # and ``candidates`` (fused top-24) + ``reranked`` (top-8) each carry the FULL
    # untruncated chunk ``text``; because RetrievalCandidate / RerankedCandidate /
    # RetrievalFilters are dataclasses, the AsyncPostgresSaver's JSON serializer falls
    # back to PICKLE for them, bloating every thread's persisted checkpoint and growing
    # it each turn. These fields use the default overwrite reducer, so returning empties
    # REPLACES the bloat in the final checkpoint. ``messages`` is deliberately NOT
    # cleared — it uses the add_messages reducer and MUST accumulate for multi-turn.
    # (Caveat: per-step intermediate checkpoints DURING a turn still serialize
    # candidates; that is transient and unavoidable with a checkpointer — this kills
    # only the cross-turn persisted bloat.)
    return {
        "message_id": str(message.id),
        "messages": [AIMessage(content=answer)],
        "candidates": [],
        "reranked": [],
        "filters": None,
        "quotes": {},
    }


# ---------------------------------------------------------------------------
# Routing.
# ---------------------------------------------------------------------------


def _route_after_retrieve(state: ResearchState) -> str:
    """Refusal gate after ``retrieve`` (§6.5.3): empty / low-vector-confidence → refuse.

    Refuses when the fused candidate list is empty (§4.2 "if 0 results") OR — only
    when rerank is DISABLED — the best vector cosine similarity is below
    :data:`VECTOR_REFUSAL_THRESHOLD` and there are zero FTS-arm hits (§6.5.3 row 2).
    When rerank is enabled the relevance-grade gate after rerank is the primary
    refusal signal, so this gate only catches the empty case in that configuration.
    """
    from app.rag.rerank import RERANK_ENABLED

    candidates = state.get("candidates", [])
    if not candidates:
        return "refuse"
    if not RERANK_ENABLED:
        best_vec = max_vector_score(candidates)
        any_fts = any(c.fts_rank is not None for c in candidates)
        if best_vec < VECTOR_REFUSAL_THRESHOLD and not any_fts:
            return "refuse"
    return "rerank"


def _route_after_rerank(state: ResearchState) -> str:
    """Coarse refusal gate after ``rerank`` (§6.5.3, P3.8 amendment): refuse only when
    every reranked candidate is graded 0 (irrelevant).

    With rerank enabled, the agent refuses at THIS stage only when NO reranked
    candidate reached :data:`RERANK_REFUSAL_MIN_GRADE` (i.e. the best grade is 0). A
    topically-adjacent-or-better candidate (grade ≥ 1) proceeds to
    ``generate_with_citations``, where the grounded prompt's rule-3 refusal — flagged
    into ``verification.refused`` — makes the precise, evidence-based refusal decision.
    This replaces the former grade-≥2 gate, which false-refused clearly-relevant docs
    that the ``reasoning_effort="minimal"`` reranker under-graded to 1 (P3.8 eval).
    On the RRF fallback (rerank timed out / failed → grades are ``None``), we do NOT
    refuse — availability beats a confidence gate we could not evaluate, and the
    grounded prompt + verify still guard hallucination.
    """
    reranked = state.get("reranked", [])
    if not reranked:
        return "refuse"
    graded = [r.relevance_grade for r in reranked if r.relevance_grade is not None]
    if graded and max(graded) < RERANK_REFUSAL_MIN_GRADE:
        return "refuse"
    return "generate_with_citations"


def _route_after_verify(state: ResearchState) -> str:
    """Conditional repair edge (§4.2): regen request → generate, else → persist.

    ``verify_citations`` returns ``verifier_feedback=True`` only when it wants the
    single bounded repair (unsupported citations over threshold AND no repair yet);
    that routes back to ``generate_with_citations``. Otherwise the turn is finalized
    (verified or flagged-partial) and proceeds to ``persist``.
    """
    if state.get("verifier_feedback"):
        return "generate_with_citations"
    return "persist"


# ---------------------------------------------------------------------------
# Graph factory.
# ---------------------------------------------------------------------------


def build_research_graph(
    provider: Any,
    session: AsyncSession,
    *,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph[ResearchState, Any, ResearchState, ResearchState]:
    """Build & compile the conversational RAG graph (§4.2).

    Parameters
    ----------
    provider:
        The :class:`~app.llm.provider.LLMProvider` the LLM nodes call (the OpenAI
        provider in the API process; ``FakeLLMProvider`` in tests).
    session:
        The ``AsyncSession`` the retrieval / persist nodes use. The caller owns the
        transaction boundary (commit after the turn); nodes only flush.
    checkpointer:
        The LangGraph checkpointer for multi-turn state, keyed by ``thread_id =
        chat_sessions.id``. Production passes an
        :class:`~langgraph.checkpoint.postgres.aio.AsyncPostgresSaver` (via
        :mod:`app.agents.checkpointer`); a test may pass a ``MemorySaver`` to exercise
        state threading offline. ``None`` compiles a stateless graph (single-turn).

    Both ``provider`` and ``session`` are captured by the node closures (the state
    stays JSON-light), and the graph is rebuilt per request so there is no
    cross-request leakage.
    """

    def _wrap(node: str, impl: Any) -> Any:
        wrapped = node_handler(AGENT_NAME, node)(impl)

        async def outer(state: ResearchState) -> dict[str, Any]:
            return await wrapped(provider, session, state)  # type: ignore[no-any-return]

        return outer

    graph: StateGraph[ResearchState, Any, ResearchState, ResearchState] = StateGraph(ResearchState)
    graph.add_node("rewrite_query", _wrap("rewrite_query", _rewrite_query_impl))
    graph.add_node("retrieve", _wrap("retrieve", _retrieve_impl))
    graph.add_node("rerank", _wrap("rerank", _rerank_impl))
    graph.add_node("generate_with_citations", _wrap("generate_with_citations", _generate_impl))
    graph.add_node("verify_citations", _wrap("verify_citations", _verify_impl))
    graph.add_node("refuse", _wrap("refuse", _refuse_impl))
    graph.add_node("persist", _wrap("persist", _persist_impl))

    graph.add_edge(START, "rewrite_query")
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_conditional_edges(
        "retrieve",
        _route_after_retrieve,
        {"rerank": "rerank", "refuse": "refuse"},
    )
    graph.add_conditional_edges(
        "rerank",
        _route_after_rerank,
        {"generate_with_citations": "generate_with_citations", "refuse": "refuse"},
    )
    graph.add_edge("generate_with_citations", "verify_citations")
    graph.add_conditional_edges(
        "verify_citations",
        _route_after_verify,
        {"generate_with_citations": "generate_with_citations", "persist": "persist"},
    )
    graph.add_edge("refuse", "persist")
    graph.add_edge("persist", END)

    return graph.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------
# Streaming runner — the SSE seam P3.7 consumes (§7.5.2).
# ---------------------------------------------------------------------------


async def run_research(
    provider: Any,
    session: AsyncSession,
    *,
    query: str,
    session_id: str | uuid.UUID,
    user_id: str | uuid.UUID,
    ctx: LLMCallContext | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    trace_id: str | None = None,
) -> AsyncGenerator[ResearchEvent]:
    """Run one research turn, yielding :data:`ResearchEvent`s for SSE (§7.5.2).

    Drives the compiled, checkpointed graph via ``astream(stream_mode=["updates",
    "custom"])`` on a SINGLE execution path — so the checkpointer threads multi-turn
    history (keyed ``thread_id = session_id``) AND tokens stream live (the generate
    node pushes deltas through ``get_stream_writer``, surfaced on the ``custom``
    channel as they arrive, not buffered). Translates the graph's stream into the
    P3.7 vocabulary:

    - ``('node', name)`` — on entry to each node (each node pushes a node-entry custom
      event first; emitted in order).
    - ``('token', text)`` — each generation delta.
    - ``('restart', {"reason": "citation_repair"})`` — at most once per turn, when
      ``verify_citations`` requests the single bounded repair (BEFORE the regenerated
      ``node`` / ``token`` events); the client discards its buffered draft.
    - ``('citation', ResolvedCitation)`` — once per surviving (verified) citation,
      AFTER verification, so an unverified citation is never emitted.
    - ``('usage', payload)`` — once, after the FINAL generation pass, with the
      ``model`` / ``promptTokens`` / ``completionTokens`` / ``costUsd`` / ``latencyMs``
      sourced from the turn's final ``generate_with_citations`` ``llm_calls`` row;
      skipped when no generation occurred (a refusal).
    - ``('done', payload)`` — terminal success; payload carries ``messageId`` /
      ``sessionId`` / ``finishReason`` / ``verificationStatus`` / ``suggestedQuestions``.
    - ``('error', envelope)`` — terminal failure (a node raised past its retries);
      yielded instead of ``done``.

    The user message is appended to the checkpointed ``messages`` as the turn's input.
    The caller owns the DB transaction: on success this commits (the assistant message
    + citations are durable as a unit); on a node failure it rolls back and yields an
    ``error`` event.
    """
    session_id = str(session_id)
    resolved_trace = coerce_trace_id_to_uuid(
        trace_id or (ctx.trace_id if ctx else str(uuid.uuid4()))
    )
    graph = build_research_graph(provider, session, checkpointer=checkpointer)
    config: dict[str, Any] = {"configurable": {"thread_id": session_id}}

    initial: ResearchState = {
        "session_id": session_id,
        "user_id": str(user_id),
        "trace_id": resolved_trace,
        "query": query,
        "messages": [HumanMessage(content=query)],
        "regen_count": 0,
        "errors": [],
    }

    final_state: dict[str, Any] = {}
    # Multi-mode astream yields (mode, data) tuples at runtime; the typed overload
    # annotates the union of stream parts, so cast the stream to the runtime shape.
    # ``stream_mode`` is passed via **kwargs so the list[str] does not have to satisfy
    # the Sequence[Literal[...]] overload at the call site (the values are valid modes).
    stream_kwargs: dict[str, Any] = {"config": config, "stream_mode": ["updates", "custom"]}
    stream = cast(
        "AsyncIterator[tuple[str, Any]]",
        graph.astream(initial, **stream_kwargs),
    )
    try:
        async for mode, chunk in stream:
            if mode == "custom":
                payload = cast("dict[str, Any]", chunk)
                kind = payload.get("type")
                if kind == _W_NODE:
                    # A node may run twice (the regen of generate_with_citations); emit
                    # node on each entry so the client's progress indicator + restart
                    # semantics (§7.5.2) see the re-entry.
                    yield ("node", payload["node"])
                elif kind == _W_TOKEN:
                    yield ("token", payload["delta"])
                elif kind == _W_RESTART:
                    # verify_citations requested the single bounded repair; tell the
                    # client to discard its buffered draft (§7.5.2). At most once/turn.
                    yield ("restart", {"reason": payload.get("reason", "citation_repair")})
            else:  # "updates": one dict {node_name: partial_state} per finished node.
                for partial in cast("dict[str, Any]", chunk).values():
                    if isinstance(partial, dict):
                        final_state.update(partial)
    except Exception as exc:  # noqa: BLE001 — translate any node failure to an SSE error.
        await session.rollback()
        logger.error("research_agent.run_failed", error_type=type(exc).__name__, error=str(exc))
        yield (
            "error",
            {
                "error": {
                    "code": _error_code(exc),
                    "message": str(exc),
                    "details": {"agent": AGENT_NAME},
                    "requestId": resolved_trace,
                }
            },
        )
        return

    # Commit the turn (assistant message + citations) as one unit.
    await session.commit()

    # Resolve + emit the verified citations (after verify, per the contract). Read
    # back through the persisted rows so the emitted shape matches GET /sessions/{id}.
    message_id = final_state.get("message_id")
    if message_id:
        from app.rag.citations import resolve_citations

        resolved = await resolve_citations(session, uuid.UUID(message_id))
        for citation in resolved:
            yield ("citation", citation)

    # Usage event (§7.5.2): the cost/token accounting for the FINAL generation pass,
    # sourced from the llm_calls row the provider recorded for it. Querying the LATEST
    # generate_with_citations row for this turn's trace_id picks the final pass even
    # after one bounded repair. A turn that never generated (a refusal) has no such row
    # — skip the usage event then (do not fail). The recorder coerces trace_id to a
    # UUID (provider._coerce_trace_id); resolved_trace already applied the same
    # coercion (coerce_trace_id_to_uuid), so the equality match holds.
    usage = await _final_generation_usage(session, resolved_trace)
    if usage is not None:
        yield ("usage", usage)

    yield (
        "done",
        {
            "messageId": message_id,
            "sessionId": session_id,
            "finishReason": final_state.get("finish_reason", "stop"),
            "verificationStatus": final_state.get("verification_status", "verified"),
            "suggestedQuestions": final_state.get("suggested_questions", []),
        },
    )


async def _final_generation_usage(
    session: AsyncSession, resolved_trace: str
) -> dict[str, Any] | None:
    """Return the §7.5.2 ``usage`` payload for the final generation pass, or ``None``.

    Queries ``llm_calls`` for the LATEST ``generate_with_citations`` row of this turn
    (``trace_id`` = ``resolved_trace``, ``agent`` = ``research_agent``,
    ``node`` = ``generate_with_citations``), ordered ``created_at DESC, id DESC`` so the
    row is the final generation pass — correct even after the single bounded repair (the
    repair adds a SECOND, newer generate row). The ``id`` tiebreak makes the pick
    deterministic when two passes share a ``created_at`` (coarse timestamp granularity).
    Returns the §7.5.2 ``usage`` fields
    (``model`` / ``promptTokens`` / ``completionTokens`` / ``costUsd`` / ``latencyMs``)
    or ``None`` when no generation row exists (e.g. a refusal that never generated),
    in which case the caller skips the usage event rather than failing.
    """
    from app.models.llm_call import LLMCall

    row = (
        await session.execute(
            select(LLMCall)
            .where(LLMCall.trace_id == uuid.UUID(resolved_trace))
            .where(LLMCall.agent == AGENT_NAME)
            .where(LLMCall.node == "generate_with_citations")
            .order_by(LLMCall.created_at.desc(), LLMCall.id.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    if row is None:
        return None
    return {
        "model": row.model,
        "promptTokens": row.prompt_tokens,
        "completionTokens": row.completion_tokens,
        "costUsd": float(row.cost_usd),
        "latencyMs": row.latency_ms,
    }


def _error_code(exc: BaseException) -> str:
    """Map a node failure to one of the §7.5.2 chat-stream error codes.

    Only ``LLM_UPSTREAM_ERROR`` / ``RATE_LIMITED`` / ``INTERNAL_ERROR`` are emitted on
    this stream (§7.5.2). A retryable provider error that exhausted retries surfaces
    as ``RATE_LIMITED`` (its dominant cause); a terminal provider/structured error as
    ``LLM_UPSTREAM_ERROR``; anything else as ``INTERNAL_ERROR``.
    """
    from app.llm.provider import LLMRetryableError, LLMTerminalError

    if isinstance(exc, LLMRetryableError):
        return "RATE_LIMITED"
    if isinstance(exc, (LLMTerminalError, StructuredOutputError)):
        return "LLM_UPSTREAM_ERROR"
    return "INTERNAL_ERROR"


__all__ = [
    "AGENT_NAME",
    "ResearchState",
    "ResearchEvent",
    "build_research_graph",
    "run_research",
    "REWRITE_REASONING_EFFORT",
    "GENERATE_REASONING_EFFORT",
    "VERIFY_REASONING_EFFORT",
    "MIN_RELEVANCE_GRADE",
    "RERANK_REFUSAL_MIN_GRADE",
    "VECTOR_REFUSAL_THRESHOLD",
    "MAX_REGEN",
]
