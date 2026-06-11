"""Pure metric computations for the RAG eval suite (§12.4.2).

These functions are deliberately I/O-free and provider-free so they are fully
unit-testable with hand-built fixtures (no DB, no OpenAI). The runner gathers raw
per-question results (retrieval candidate doc ids, the emitted citations, the
refusal flag, the judge scores) and feeds them here to produce the aggregate
metrics dict the gates consume.

Metric definitions (architect decision 5 / §12.4.2):

- **recall@10** — fraction of ANSWERABLE questions whose ALL expected supporting
  documents appear among the documents of the fused top-10 chunks. (Dedup the fused
  candidates to document ids in fused order; take the documents of the first 10
  chunks.)
- **MRR** — mean over answerable questions of ``1 / rank`` of the FIRST expected
  document in the fused candidate list (1-based rank in fused order; 0 if none
  appears).
- **citation validity** (==1.00 hard) — every cited chunk id exists AND was in the
  retrieved set for that question. Computed over ALL emitted citations across all
  questions.
- **citation recall** (>=0.80 report-only) — fraction of answerable questions citing
  >=1 expected supporting document.
- **citation precision** (>=0.90, LLM-judge) — fraction of citations whose chunk
  actually supports the cited sentence (mean of the per-citation judge scores).
- **faithfulness / answer relevance** (>=0.85, LLM-judge) — means of the per-question
  judge scores over the judged questions.
- **refusal correctness** (hard) — all ``expectRefusal`` questions refused AND zero
  answerable questions refused.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

# Recall@10 uses the documents of the first this-many fused chunks.
RECALL_AT_K = 10


@dataclass(slots=True)
class QuestionResult:
    """Raw per-question result the runner assembles; the metrics consume it.

    All retrieval/citation fields are deterministic (no LLM beyond the embedding);
    the judge fields are means in ``[0, 1]`` from the gpt-5 judge, or ``None`` when a
    judge did not run for that question (e.g. a refusal has no faithfulness score).
    """

    question_id: str
    expect_refusal: bool
    #: Expected supporting documents (resolved gold ``documents.id`` UUIDs).
    expected_doc_ids: set[uuid.UUID] = field(default_factory=set)
    #: Document ids in FUSED candidate order (deduped to first appearance), from
    #: ``embed_and_search`` — the deterministic retrieval signal.
    retrieved_doc_ids_in_order: list[uuid.UUID] = field(default_factory=list)
    #: Every chunk id returned by retrieval for this question (the "retrieved set"
    #: the citation-validity check tests membership against).
    retrieved_chunk_ids: set[uuid.UUID] = field(default_factory=set)
    #: Whether the agent refused this turn (persisted ``verification.refused``).
    refused: bool = False
    #: Documents actually cited by the agent's answer.
    cited_doc_ids: set[uuid.UUID] = field(default_factory=set)
    #: Chunk ids actually cited by the agent's answer (for the validity check).
    cited_chunk_ids: list[uuid.UUID] = field(default_factory=list)
    #: Per-citation validity: each cited chunk id exists AND was in the retrieved
    #: set. One bool per emitted citation (parallel to ``cited_chunk_ids``).
    citation_valid_flags: list[bool] = field(default_factory=list)
    #: Mean faithfulness judge score for this question (None if not judged).
    faithfulness: float | None = None
    #: Answer-relevance judge score for this question (None if not judged).
    answer_relevance: float | None = None
    #: Per-citation precision judge scores for this question (empty if none).
    citation_precision_scores: list[float] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Deterministic retrieval metrics.
# ---------------------------------------------------------------------------


def recall_at_k(
    expected_doc_ids: set[uuid.UUID],
    retrieved_doc_ids_in_order: list[uuid.UUID],
    *,
    k: int = RECALL_AT_K,
) -> float:
    """1.0 if ALL expected docs are in the top-``k`` retrieved docs, else 0.0.

    Per-question recall@k is all-or-nothing over the expected set: every expected
    supporting document must appear among the documents of the first ``k`` fused
    chunks. An empty expected set is vacuously satisfied (returns 1.0) — but the
    aggregate only ever passes ANSWERABLE questions here.
    """
    if not expected_doc_ids:
        return 1.0
    top_k = set(retrieved_doc_ids_in_order[:k])
    return 1.0 if expected_doc_ids <= top_k else 0.0


def reciprocal_rank(
    expected_doc_ids: set[uuid.UUID],
    retrieved_doc_ids_in_order: list[uuid.UUID],
) -> float:
    """``1 / rank`` of the FIRST expected doc in fused order; 0.0 if none appears.

    Rank is 1-based over the deduped fused document order. The first position at
    which any expected document appears determines the reciprocal rank.
    """
    if not expected_doc_ids:
        return 0.0
    for idx, doc_id in enumerate(retrieved_doc_ids_in_order, start=1):
        if doc_id in expected_doc_ids:
            return 1.0 / idx
    return 0.0


# ---------------------------------------------------------------------------
# Aggregate computation over all questions.
# ---------------------------------------------------------------------------


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


@dataclass(frozen=True, slots=True)
class AggregateMetrics:
    """The §12.4.2 metric values aggregated over a full run.

    ``recall_at_10`` / ``mrr`` are over answerable questions; the judge means are
    over the questions/citations actually judged; ``citation_validity`` /
    ``citation_recall`` / ``refusal_correctness`` are deterministic. The ``*_count``
    fields make the aggregates auditable in the report.
    """

    recall_at_10: float
    mrr: float
    faithfulness: float
    answer_relevance: float
    citation_precision: float
    citation_recall: float
    citation_validity: float
    refusal_correct: bool
    # Auditing counts.
    answerable_count: int
    refusal_count: int
    refusals_correct: int  # expectRefusal questions that DID refuse
    false_refusals: int  # answerable questions that wrongly refused
    total_citations: int
    invalid_citations: int

    def as_dict(self) -> dict[str, object]:
        """Render the aggregate as a JSON-serialisable dict for the report."""
        return {
            "recallAt10": round(self.recall_at_10, 4),
            "mrr": round(self.mrr, 4),
            "faithfulness": round(self.faithfulness, 4),
            "answerRelevance": round(self.answer_relevance, 4),
            "citationPrecision": round(self.citation_precision, 4),
            "citationRecall": round(self.citation_recall, 4),
            "citationValidity": round(self.citation_validity, 4),
            "refusalCorrect": self.refusal_correct,
            "answerableCount": self.answerable_count,
            "refusalCount": self.refusal_count,
            "refusalsCorrect": self.refusals_correct,
            "falseRefusals": self.false_refusals,
            "totalCitations": self.total_citations,
            "invalidCitations": self.invalid_citations,
        }


def compute_aggregate(results: list[QuestionResult]) -> AggregateMetrics:
    """Aggregate per-question raw results into the §12.4.2 metric values.

    PURE: no I/O, no LLM. All inputs are already-gathered raw signals on each
    :class:`QuestionResult`.
    """
    answerable = [r for r in results if not r.expect_refusal]
    refusal_qs = [r for r in results if r.expect_refusal]

    # -- retrieval (answerable only) --
    recall_vals = [
        recall_at_k(r.expected_doc_ids, r.retrieved_doc_ids_in_order) for r in answerable
    ]
    rr_vals = [
        reciprocal_rank(r.expected_doc_ids, r.retrieved_doc_ids_in_order) for r in answerable
    ]

    # -- judge means (only where a judge ran) --
    faith_vals = [r.faithfulness for r in results if r.faithfulness is not None]
    rel_vals = [r.answer_relevance for r in results if r.answer_relevance is not None]
    precision_vals: list[float] = []
    for r in results:
        precision_vals.extend(r.citation_precision_scores)

    # -- citation validity (all citations across all questions) --
    valid_flags: list[bool] = []
    for r in results:
        valid_flags.extend(r.citation_valid_flags)
    total_citations = len(valid_flags)
    invalid_citations = sum(1 for f in valid_flags if not f)
    citation_validity = (
        (total_citations - invalid_citations) / total_citations if total_citations else 1.0
    )

    # -- citation recall (answerable questions citing >=1 expected doc) --
    cite_recall_hits = sum(1 for r in answerable if r.cited_doc_ids & r.expected_doc_ids)
    citation_recall = cite_recall_hits / len(answerable) if answerable else 0.0

    # -- refusal correctness --
    refusals_correct = sum(1 for r in refusal_qs if r.refused)
    false_refusals = sum(1 for r in answerable if r.refused)
    refusal_correct = (refusals_correct == len(refusal_qs)) and (false_refusals == 0)

    return AggregateMetrics(
        recall_at_10=_mean(recall_vals),
        mrr=_mean(rr_vals),
        faithfulness=_mean([float(v) for v in faith_vals]),
        answer_relevance=_mean([float(v) for v in rel_vals]),
        citation_precision=_mean(precision_vals),
        citation_recall=citation_recall,
        citation_validity=citation_validity,
        refusal_correct=refusal_correct,
        answerable_count=len(answerable),
        refusal_count=len(refusal_qs),
        refusals_correct=refusals_correct,
        false_refusals=false_refusals,
        total_citations=total_citations,
        invalid_citations=invalid_citations,
    )


__all__ = [
    "RECALL_AT_K",
    "QuestionResult",
    "AggregateMetrics",
    "recall_at_k",
    "reciprocal_rank",
    "compute_aggregate",
]
