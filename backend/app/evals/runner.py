"""RAG eval orchestration (§12.4.3) — the harness shared by the CLI and pytest.

For each golden question this:

1. runs ``embed_and_search`` directly (cheap — embedding only) to compute the
   deterministic retrieval metrics (recall@10, MRR) and to capture the retrieved
   chunk-id set the citation-validity check tests membership against;
2. runs the FULL ``run_research`` turn (fresh ``chat_sessions`` row per question,
   ``checkpointer=None`` → single-turn) to produce the answer + verified citations,
   then reads back the persisted ``chat_messages`` row to get the refusal flag from
   ``retrieval_meta["refused"]``;
3. calls the gpt-5 LLM judges (faithfulness, answer relevance, citation precision) —
   never the same call that produced the answer;
4. assembles a :class:`~app.evals.metrics.QuestionResult` and a per-question report
   record.

After all questions it computes the aggregate metrics + gate verdicts and sums the
run's eval cost from ``llm_calls.cost_usd`` over the run's trace ids.

A ``retrieval_only`` mode (cheap iteration) runs ONLY step 1 so retrieval gates can
be cleared before any judge/answer spend.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import func, select

from app.agents.graph_utils import retry_with_backoff
from app.agents.research_agent import run_research
from app.evals.dataset import (
    GoldenQuestion,
    load_golden_questions,
    resolve_gold_documents,
)
from app.evals.gates import GateResult, apply_gates
from app.evals.metrics import QuestionResult, compute_aggregate
from app.evals.prompts import (
    ANSWER_RELEVANCE_SYSTEM,
    CITATION_PRECISION_SYSTEM,
    FAITHFULNESS_SYSTEM,
    JUDGE_RUBRIC_VERSION,
    AnswerRelevanceVerdict,
    CitationPrecisionVerdict,
    FaithfulnessVerdict,
    build_answer_relevance_prompt,
    build_citation_precision_prompt,
    build_faithfulness_prompt,
)
from app.llm.models import ModelRole
from app.llm.provider import (
    BaseModelT,
    LLMCallContext,
    LLMProviderError,
)
from app.models.chat import ChatMessage, ChatSession
from app.models.document_chunk import DocumentChunk
from app.models.llm_call import LLMCall
from app.models.user import User
from app.rag.citations import resolve_citations
from app.rag.retrieval import RetrievalCandidate, embed_and_search

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from app.evals.metrics import AggregateMetrics
    from app.llm.provider import LLMProvider

# The eval user seeded once per run (architect decision 3).
EVAL_USER_EMAIL = "eval@pathword.local"
EVAL_USER_ROLE = "analyst"

# Judge reasoning budget: "low" keeps the gpt-5 judge fast enough for a full 50-Q run
# in minutes (the §12.4.4 CI cadence). "medium" is more accurate on the nuanced
# per-citation precision verdict but ~3-5x slower per call (a full run stretched past
# an hour), so it is impractical here; the residual citation-precision judge variance
# at "low" is a documented limitation (see docs/eval-history.md). Determinism comes
# from reasoning_effort + strict structured output, not temperature (the provider
# omits temperature on reasoning models — "temperature 0" per §12.4.2).
JUDGE_REASONING_EFFORT = "low"
# Token ceiling for a judge call — a handful of short per-claim/per-citation verdicts.
JUDGE_MAX_TOKENS = 4000
# Judge calls retry transient provider errors (a gpt-5 reasoning judge occasionally
# exceeds the client timeout — see [[pathword-ingestion-tuning]]). A run spans
# hundreds of judge calls, so a single un-retried ReadTimeout must not abort it.
JUDGE_MAX_ATTEMPTS = 4


@dataclass(slots=True)
class QuestionReport:
    """The per-question record written to ``--report`` (one per golden question)."""

    id: str
    persona: str
    question: str
    expect_refusal: bool
    trace_id: str
    must_cite_any: list[str]
    expected_doc_ids: list[str]
    answer: str
    refused: bool
    verification_status: str | None
    retrieved_doc_ids_top10: list[str]
    cited_doc_ids: list[str]
    cited_chunk_ids: list[str]
    citation_valid_flags: list[bool]
    recall_at_10: float
    reciprocal_rank: float
    faithfulness: float | None
    answer_relevance: float | None
    citation_precision_scores: list[float]
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "persona": self.persona,
            "question": self.question,
            "expectRefusal": self.expect_refusal,
            "traceId": self.trace_id,
            "mustCiteAny": self.must_cite_any,
            "expectedDocIds": self.expected_doc_ids,
            "answer": self.answer,
            "refused": self.refused,
            "verificationStatus": self.verification_status,
            "retrievedDocIdsTop10": self.retrieved_doc_ids_top10,
            "citedDocIds": self.cited_doc_ids,
            "citedChunkIds": self.cited_chunk_ids,
            "citationValidFlags": self.citation_valid_flags,
            "recallAt10": round(self.recall_at_10, 4),
            "reciprocalRank": round(self.reciprocal_rank, 4),
            "faithfulness": self.faithfulness,
            "answerRelevance": self.answer_relevance,
            "citationPrecisionScores": self.citation_precision_scores,
            "error": self.error,
        }


@dataclass(slots=True)
class EvalRunResult:
    """The full eval run output: per-question records + aggregate + gates + cost."""

    aggregate: AggregateMetrics
    gates: dict[str, GateResult]
    gates_passed: bool
    per_question: list[QuestionReport]
    total_cost_usd: float
    trace_ids: list[str]
    rubric_version: str = JUDGE_RUBRIC_VERSION

    def as_dict(self) -> dict[str, Any]:
        return {
            "rubricVersion": self.rubric_version,
            "gatesPassed": self.gates_passed,
            "aggregate": self.aggregate.as_dict(),
            "gates": {name: g.as_dict() for name, g in self.gates.items()},
            "totalCostUsd": round(self.total_cost_usd, 6),
            "traceIds": self.trace_ids,
            "perQuestion": [r.as_dict() for r in self.per_question],
        }


def _trace_id_for(question_id: str) -> str:
    """A deterministic, unique trace id per question (so cost/judge rows join)."""
    # uuid4 keeps each run's trace ids globally unique; the question id is folded in
    # by way of a uuid5 over a per-run nonce so two runs never collide on a row.
    return str(uuid.uuid5(uuid.uuid4(), question_id))


async def _ensure_eval_user(session: AsyncSession) -> uuid.UUID:
    """Idempotently look up / create the single eval user; return its id."""
    from app.core.security import hash_password

    existing = (
        await session.execute(select(User).where(User.email == EVAL_USER_EMAIL))
    ).scalar_one_or_none()
    if existing is not None:
        return existing.id
    user = User(
        email=EVAL_USER_EMAIL,
        full_name="Eval Harness",
        role=EVAL_USER_ROLE,
        password_hash=hash_password("Pathword!Eval1"),
        is_active=True,
    )
    session.add(user)
    await session.flush()
    return user.id


async def _create_session(session: AsyncSession, user_id: uuid.UUID, qid: str) -> uuid.UUID:
    """Create a FRESH chat_sessions row for one question (single-turn independence)."""
    chat = ChatSession(
        user_id=user_id,
        title=f"eval-{qid}",
        langgraph_thread_id=str(uuid.uuid4()),
    )
    session.add(chat)
    await session.flush()
    return chat.id


def _dedup_docs_in_order(candidates: list[RetrievalCandidate]) -> list[uuid.UUID]:
    """Document ids in fused candidate order, deduped to first appearance."""
    seen: set[uuid.UUID] = set()
    ordered: list[uuid.UUID] = []
    for c in candidates:
        if c.document_id not in seen:
            seen.add(c.document_id)
            ordered.append(c.document_id)
    return ordered


async def _run_retrieval(
    provider: LLMProvider,
    session: AsyncSession,
    question: GoldenQuestion,
    trace_id: str,
) -> tuple[list[uuid.UUID], set[uuid.UUID]]:
    """Run ``embed_and_search`` for one question (no answer generation).

    Returns ``(doc_ids_in_fused_order, retrieved_chunk_ids)``. Uses NO filters — the
    deterministic retrieval metric measures the raw hybrid retriever's recall, the
    same signal the agent's ``retrieve`` node sees before any rewrite-derived filter.
    """
    ctx = LLMCallContext(trace_id=trace_id, agent="eval", node="retrieve")
    candidates = await embed_and_search(provider, session, query_text=question.question, ctx=ctx)
    doc_order = _dedup_docs_in_order(candidates)
    chunk_ids = {c.chunk_id for c in candidates}
    return doc_order, chunk_ids


async def _run_answer_turn(
    provider: LLMProvider,
    session: AsyncSession,
    question: GoldenQuestion,
    user_id: uuid.UUID,
    trace_id: str,
) -> tuple[str, bool, str | None, list[Any]]:
    """Run one full ``run_research`` turn; return (answer, refused, status, citations).

    Drives ``run_research`` to completion (single-turn, ``checkpointer=None``), then
    reads the persisted ``ChatMessage`` by the ``done`` payload's ``messageId`` and
    takes the refusal signal from ``retrieval_meta["refused"]`` (architect decision 2,
    NOT string-matching). Returns the resolved citation objects for the judges.
    """
    chat_session_id = await _create_session(session, user_id, question.id)
    message_id: str | None = None
    verification_status: str | None = None
    error: str | None = None

    async for event, payload in run_research(
        provider,
        session,
        query=question.question,
        session_id=chat_session_id,
        user_id=user_id,
        checkpointer=None,
        trace_id=trace_id,
    ):
        if event == "done":
            message_id = payload.get("messageId")
            verification_status = payload.get("verificationStatus")
        elif event == "error":
            error = str(payload.get("error", {}).get("message", "unknown error"))

    if error is not None or message_id is None:
        # A terminal node failure (e.g. an empty generation) rolled the turn back.
        return (f"[error] {error or 'no message persisted'}", False, None, [])

    msg = await session.get(ChatMessage, uuid.UUID(message_id))
    refused = bool(msg.retrieval_meta.get("refused", False)) if msg is not None else False
    answer = msg.content if msg is not None else ""
    citations = await resolve_citations(session, uuid.UUID(message_id))
    return answer, refused, verification_status, citations


async def _judge_complete(
    provider: LLMProvider,
    *,
    system: str,
    prompt: str,
    schema: type[BaseModelT],
    ctx: LLMCallContext,
) -> BaseModelT | None:
    """One judge ``complete_structured`` call, resilient to a transient timeout.

    Retries **only** transient ``LLMRetryableError`` (a gpt-5 reasoning judge call can
    occasionally exceed the OpenAI client timeout — see [[pathword-ingestion-tuning]])
    up to :data:`JUDGE_MAX_ATTEMPTS` via the shared :func:`retry_with_backoff`. A
    structured-output failure, a terminal error, or a transient error that survives
    all retries returns ``None`` so the caller degrades that single verdict (excluded
    from the metric mean) instead of aborting the whole multi-hundred-call run on one
    blip.
    """
    try:
        return await retry_with_backoff(
            lambda: provider.complete_structured(
                role=ModelRole.SYNTHESIS,
                system=system,
                prompt=prompt,
                schema=schema,
                ctx=ctx,
                max_tokens=JUDGE_MAX_TOKENS,
                reasoning_effort=JUDGE_REASONING_EFFORT,
            ),
            max_attempts=JUDGE_MAX_ATTEMPTS,
        )
    except LLMProviderError:
        # StructuredOutputError / LLMTerminalError / exhausted LLMRetryableError.
        return None


async def _judge_faithfulness(
    provider: LLMProvider,
    question: GoldenQuestion,
    answer: str,
    citations: Sequence[Any],
    chunk_text_by_id: dict[uuid.UUID, str],
    trace_id: str,
) -> float | None:
    """gpt-5 faithfulness judge: mean per-claim support score, or None if no claims."""
    if not answer.strip():
        return None
    evidence = _render_cited_evidence(citations, chunk_text_by_id)
    ctx = LLMCallContext(trace_id=trace_id, agent="eval", node="judge")
    verdict = await _judge_complete(
        provider,
        system=FAITHFULNESS_SYSTEM,
        prompt=build_faithfulness_prompt(question.question, answer, evidence),
        schema=FaithfulnessVerdict,
        ctx=ctx,
    )
    if verdict is None or not verdict.claims:
        return None
    return sum(_clamp(c.score) for c in verdict.claims) / len(verdict.claims)


async def _judge_answer_relevance(
    provider: LLMProvider,
    question: GoldenQuestion,
    answer: str,
    trace_id: str,
) -> float | None:
    """gpt-5 answer-relevance judge: single score vs the reference answer."""
    if not answer.strip():
        return None
    ctx = LLMCallContext(trace_id=trace_id, agent="eval", node="judge")
    verdict = await _judge_complete(
        provider,
        system=ANSWER_RELEVANCE_SYSTEM,
        prompt=build_answer_relevance_prompt(question.question, question.referenceAnswer, answer),
        schema=AnswerRelevanceVerdict,
        ctx=ctx,
    )
    if verdict is None:
        return None
    return _clamp(verdict.score)


async def _judge_citation_precision(
    provider: LLMProvider,
    question: GoldenQuestion,
    answer: str,
    citations: Sequence[Any],
    chunk_text_by_id: dict[uuid.UUID, str],
    trace_id: str,
) -> list[float]:
    """gpt-5 citation-precision judge: one support score per emitted citation."""
    if not citations:
        return []
    block = _render_citations_for_judge(answer, citations, chunk_text_by_id)
    ctx = LLMCallContext(trace_id=trace_id, agent="eval", node="judge")
    verdict = await _judge_complete(
        provider,
        system=CITATION_PRECISION_SYSTEM,
        prompt=build_citation_precision_prompt(question.question, block),
        schema=CitationPrecisionVerdict,
        ctx=ctx,
    )
    if verdict is None:
        return []
    # Map verdicts back by 1-based index; default a missing verdict to 0.0.
    by_index = {v.index: _clamp(v.score) for v in verdict.citations}
    return [by_index.get(i, 0.0) for i in range(1, len(citations) + 1)]


def _clamp(score: float) -> float:
    """Clamp a judge score into [0, 1] (defensive against an out-of-rubric value)."""
    return max(0.0, min(1.0, float(score)))


def _render_cited_evidence(citations: Sequence[Any], chunk_text_by_id: dict[uuid.UUID, str]) -> str:
    """Render the cited chunks as the EVIDENCE block for the faithfulness judge.

    Uses the FULL cited chunk text (what the answer was actually grounded against),
    not the 200-char citation ``quote`` snippet — a grounded claim can be supported by
    a sentence elsewhere in the chunk that the short quote does not contain, so judging
    against the quote alone would spuriously fail faithfulness. Falls back to the quote
    when the chunk text is unavailable (e.g. a deleted chunk).
    """
    if not citations:
        return "(no citations)"
    blocks: list[str] = []
    for c in citations:
        chunk_text = chunk_text_by_id.get(c.chunkId, "") if c.chunkId is not None else ""
        body = chunk_text or c.quote
        blocks.append(f'[{c.marker}] "{c.title}":\n{body}')
    return "\n\n".join(blocks)


def _render_citations_for_judge(
    answer: str,
    citations: Sequence[Any],
    chunk_text_by_id: dict[uuid.UUID, str],
) -> str:
    """Render each citation's (sentence, quote, full chunk) for the precision judge."""
    blocks: list[str] = []
    for i, c in enumerate(citations, start=1):
        sentence = _sentence_for_marker(answer, c.marker)
        chunk_text = chunk_text_by_id.get(c.chunkId, "") if c.chunkId is not None else ""
        blocks.append(
            f'CITATION {i} (marker [{c.marker}], document "{c.title}"):\n'
            f"  SENTENCE: {sentence}\n"
            f"  QUOTE: {c.quote}\n"
            f"  CHUNK: {chunk_text}"
        )
    return "\n\n".join(blocks)


def _sentence_for_marker(answer: str, marker: int) -> str:
    """Best-effort: the sentence in ``answer`` carrying ``[marker]`` (else whole answer)."""
    import re

    for sentence in re.split(r"(?<=[.!?])\s+", answer.strip()):
        if f"[{marker}]" in sentence:
            return sentence.strip()
    return answer.strip()


async def _chunk_text_map(session: AsyncSession, citations: Sequence[Any]) -> dict[uuid.UUID, str]:
    """Load the full chunk text for every cited chunk id (for the precision judge)."""
    chunk_ids = [c.chunkId for c in citations if c.chunkId is not None]
    if not chunk_ids:
        return {}
    rows = (
        await session.execute(
            select(DocumentChunk.id, DocumentChunk.text).where(DocumentChunk.id.in_(chunk_ids))
        )
    ).all()
    return {cid: text for cid, text in rows}


async def _sum_eval_cost(session: AsyncSession, trace_ids: list[str]) -> float:
    """Sum ``llm_calls.cost_usd`` over the run's trace ids (the eval run's own spend)."""
    if not trace_ids:
        return 0.0
    coerced = [uuid.UUID(t) for t in trace_ids]
    total = (
        await session.execute(
            select(func.coalesce(func.sum(LLMCall.cost_usd), 0)).where(
                LLMCall.trace_id.in_(coerced)
            )
        )
    ).scalar_one()
    return float(total)


@dataclass(slots=True)
class _Raw:
    """Intermediate per-question gather (result + report) before aggregation."""

    result: QuestionResult
    report: QuestionReport


async def run_eval(
    provider: LLMProvider,
    session: AsyncSession,
    *,
    dataset_path: str,
    retrieval_only: bool = False,
    mock_dir: str | None = None,
    on_progress: Any | None = None,
) -> EvalRunResult:
    """Run the RAG eval over ``dataset_path``; return the assembled result + gates.

    ``retrieval_only`` runs ONLY the deterministic retrieval pass (no ``run_research``,
    no judges) so retrieval gates can be cleared cheaply before any answer/judge spend.
    ``on_progress`` (if given) is called ``on_progress(i, n, question_id)`` per question.
    """
    questions = load_golden_questions(dataset_path)
    gold_map = await resolve_gold_documents(session, questions, mock_dir=mock_dir)

    user_id = await _ensure_eval_user(session)
    await session.commit()

    trace_ids: list[str] = []
    raws: list[_Raw] = []

    for i, q in enumerate(questions, start=1):
        if on_progress is not None:
            on_progress(i, len(questions), q.id)
        trace_id = _trace_id_for(q.id)
        trace_ids.append(trace_id)
        expected = {gold_map[g] for g in q.mustCiteAny if g in gold_map}

        doc_order, chunk_ids = await _run_retrieval(provider, session, q, trace_id)

        raw = QuestionResult(
            question_id=q.id,
            expect_refusal=q.expectRefusal,
            expected_doc_ids=expected,
            retrieved_doc_ids_in_order=doc_order,
            retrieved_chunk_ids=chunk_ids,
        )
        report = QuestionReport(
            id=q.id,
            persona=q.persona,
            question=q.question,
            expect_refusal=q.expectRefusal,
            trace_id=trace_id,
            must_cite_any=q.mustCiteAny,
            expected_doc_ids=[str(d) for d in expected],
            answer="",
            refused=False,
            verification_status=None,
            retrieved_doc_ids_top10=[str(d) for d in doc_order[:10]],
            cited_doc_ids=[],
            cited_chunk_ids=[],
            citation_valid_flags=[],
            recall_at_10=0.0,
            reciprocal_rank=0.0,
            faithfulness=None,
            answer_relevance=None,
            citation_precision_scores=[],
        )
        from app.evals.metrics import recall_at_k, reciprocal_rank

        report.recall_at_10 = recall_at_k(expected, doc_order)
        report.reciprocal_rank = reciprocal_rank(expected, doc_order)

        if retrieval_only:
            raws.append(_Raw(result=raw, report=report))
            await session.commit()
            continue

        answer, refused, status, citations = await _run_answer_turn(
            provider, session, q, user_id, trace_id
        )
        await session.commit()

        # Citation validity: each cited chunk exists AND was in the retrieved set.
        chunk_text_by_id = await _chunk_text_map(session, citations)
        cited_chunk_ids = [c.chunkId for c in citations if c.chunkId is not None]
        valid_flags = [cid in chunk_ids for cid in cited_chunk_ids]
        cited_doc_ids = {c.documentId for c in citations}

        raw.refused = refused
        raw.cited_doc_ids = cited_doc_ids
        raw.cited_chunk_ids = cited_chunk_ids
        raw.citation_valid_flags = valid_flags

        report.answer = answer
        report.refused = refused
        report.verification_status = status
        report.cited_doc_ids = [str(d) for d in cited_doc_ids]
        report.cited_chunk_ids = [str(c) for c in cited_chunk_ids]
        report.citation_valid_flags = valid_flags

        # Judges (skip on a refusal — no factual answer/citations to grade).
        if not refused and answer and not answer.startswith("[error]"):
            raw.faithfulness = await _judge_faithfulness(
                provider, q, answer, citations, chunk_text_by_id, trace_id
            )
            raw.answer_relevance = await _judge_answer_relevance(provider, q, answer, trace_id)
            raw.citation_precision_scores = await _judge_citation_precision(
                provider, q, answer, citations, chunk_text_by_id, trace_id
            )
            report.faithfulness = raw.faithfulness
            report.answer_relevance = raw.answer_relevance
            report.citation_precision_scores = raw.citation_precision_scores
            await session.commit()

        raws.append(_Raw(result=raw, report=report))

    aggregate = compute_aggregate([r.result for r in raws])
    gates_passed, gates = apply_gates(aggregate)
    total_cost = await _sum_eval_cost(session, trace_ids)

    return EvalRunResult(
        aggregate=aggregate,
        gates=gates,
        gates_passed=gates_passed,
        per_question=[r.report for r in raws],
        total_cost_usd=total_cost,
        trace_ids=trace_ids,
    )


def render_markdown_table(result: EvalRunResult) -> str:
    """Render the §12.4.3 markdown metrics table for stdout / a PR description."""
    lines = [
        "| Metric | Value | Threshold | Gate |",
        "|---|---|---|---|",
    ]
    label = {
        "recall@10": "retrieval recall@10",
        "mrr": "retrieval MRR",
        "faithfulness": "faithfulness",
        "answer_relevance": "answer relevance",
        "citation_precision": "citation precision",
        "citation_recall": "citation recall",
        "citation_validity": "citation validity",
        "refusal_correctness": "refusal correctness",
    }
    order = [
        "recall@10",
        "mrr",
        "faithfulness",
        "answer_relevance",
        "citation_precision",
        "citation_recall",
        "citation_validity",
        "refusal_correctness",
    ]
    for name in order:
        g = result.gates[name]
        if isinstance(g.value, bool):
            value_s = "yes" if g.value else "no"
            thr_s = "5/5 + 0 false"
        else:
            value_s = f"{g.value:.4f}"
            thr_s = f"{g.op} {g.threshold}"
        if not g.gating:
            status = "PASS (report-only)" if g.passed else "below (report-only)"
        else:
            status = "PASS" if g.passed else "FAIL"
        lines.append(f"| {label[name]} | {value_s} | {thr_s} | {status} |")
    lines.append("")
    lines.append(f"**Gates passed:** {'YES' if result.gates_passed else 'NO'}")
    lines.append(f"**Total eval cost (llm_calls.cost_usd):** ${result.total_cost_usd:.4f}")
    return "\n".join(lines)


__all__ = [
    "EvalRunResult",
    "QuestionReport",
    "run_eval",
    "render_markdown_table",
    "EVAL_USER_EMAIL",
]
