"""Unit tests for the PURE eval metric + gate logic (§12.4.2).

Deterministic, DB-less, key-less — these run in the normal ``pytest`` gate (NOT
marked ``evals``). They cover recall@10, MRR rank math, citation validity, citation
recall, refusal correctness, and every ``apply_gates`` threshold boundary with
hand-built fixtures.
"""

from __future__ import annotations

import uuid

from app.evals.gates import (
    ANSWER_RELEVANCE_MIN,
    CITATION_PRECISION_MIN,
    CITATION_VALIDITY_EXACT,
    FAITHFULNESS_MIN,
    MRR_MIN,
    RECALL_AT_10_MIN,
    apply_gates,
)
from app.evals.metrics import (
    AggregateMetrics,
    QuestionResult,
    compute_aggregate,
    recall_at_k,
    reciprocal_rank,
)


def _ids(n: int) -> list[uuid.UUID]:
    """n deterministic distinct UUIDs."""
    return [uuid.UUID(int=i) for i in range(1, n + 1)]


# ---------------------------------------------------------------------------
# recall@10
# ---------------------------------------------------------------------------


def test_recall_all_gold_present() -> None:
    ids = _ids(12)
    expected = {ids[2], ids[5]}
    # both within the first 10
    assert recall_at_k(expected, ids, k=10) == 1.0


def test_recall_partial_gold_missing_one() -> None:
    ids = _ids(12)
    # ids[11] (12th) is OUTSIDE the top-10 -> all-or-nothing recall fails
    expected = {ids[0], ids[11]}
    assert recall_at_k(expected, ids, k=10) == 0.0


def test_recall_none_present() -> None:
    ids = _ids(10)
    other = uuid.UUID(int=999)
    assert recall_at_k({other}, ids, k=10) == 0.0


def test_recall_any_of_gold_satisfied_by_full_set() -> None:
    # recall is over the FULL expected set (all must be present); a single present
    # gold among two missing does not satisfy it.
    ids = _ids(10)
    expected = {ids[0], uuid.UUID(int=999)}
    assert recall_at_k(expected, ids, k=10) == 0.0


# ---------------------------------------------------------------------------
# MRR rank math
# ---------------------------------------------------------------------------


def test_mrr_rank_one() -> None:
    ids = _ids(5)
    assert reciprocal_rank({ids[0]}, ids) == 1.0


def test_mrr_rank_three() -> None:
    ids = _ids(5)
    assert reciprocal_rank({ids[2]}, ids) == 1.0 / 3


def test_mrr_first_of_multiple_gold_wins() -> None:
    ids = _ids(5)
    # gold at positions 2 and 4 -> reciprocal of the FIRST (position 2)
    assert reciprocal_rank({ids[1], ids[3]}, ids) == 1.0 / 2


def test_mrr_absent_is_zero() -> None:
    ids = _ids(5)
    assert reciprocal_rank({uuid.UUID(int=999)}, ids) == 0.0


# ---------------------------------------------------------------------------
# citation validity (chunk-in-retrieved-set vs not)
# ---------------------------------------------------------------------------


def test_citation_validity_all_valid() -> None:
    r = QuestionResult(
        question_id="q1",
        expect_refusal=False,
        citation_valid_flags=[True, True, True],
    )
    agg = compute_aggregate([r])
    assert agg.citation_validity == 1.0
    assert agg.total_citations == 3
    assert agg.invalid_citations == 0


def test_citation_validity_one_invalid_breaks_hard_gate() -> None:
    r = QuestionResult(
        question_id="q1",
        expect_refusal=False,
        citation_valid_flags=[True, False, True],
    )
    agg = compute_aggregate([r])
    assert agg.citation_validity < 1.0
    assert agg.invalid_citations == 1


def test_citation_validity_no_citations_is_one() -> None:
    # Vacuously valid when nothing was cited (e.g. an all-refusal run).
    r = QuestionResult(question_id="q1", expect_refusal=True, refused=True)
    agg = compute_aggregate([r])
    assert agg.citation_validity == 1.0
    assert agg.total_citations == 0


# ---------------------------------------------------------------------------
# citation recall
# ---------------------------------------------------------------------------


def test_citation_recall_hits_and_misses() -> None:
    g1, g2, other = uuid.UUID(int=1), uuid.UUID(int=2), uuid.UUID(int=9)
    hit = QuestionResult(
        question_id="hit",
        expect_refusal=False,
        expected_doc_ids={g1},
        cited_doc_ids={g1, other},
    )
    miss = QuestionResult(
        question_id="miss",
        expect_refusal=False,
        expected_doc_ids={g2},
        cited_doc_ids={other},
    )
    agg = compute_aggregate([hit, miss])
    assert agg.citation_recall == 0.5


# ---------------------------------------------------------------------------
# refusal correctness
# ---------------------------------------------------------------------------


def test_refusal_correct_all_refused_no_false() -> None:
    refusal = QuestionResult(question_id="r", expect_refusal=True, refused=True)
    answerable = QuestionResult(question_id="a", expect_refusal=False, refused=False)
    agg = compute_aggregate([refusal, answerable])
    assert agg.refusal_correct is True
    assert agg.refusals_correct == 1
    assert agg.false_refusals == 0


def test_refusal_missed_refusal_fails() -> None:
    # An adversarial question that did NOT refuse.
    refusal = QuestionResult(question_id="r", expect_refusal=True, refused=False)
    agg = compute_aggregate([refusal])
    assert agg.refusal_correct is False
    assert agg.refusals_correct == 0


def test_refusal_false_refusal_fails() -> None:
    # An answerable question that wrongly refused.
    answerable = QuestionResult(question_id="a", expect_refusal=False, refused=True)
    agg = compute_aggregate([answerable])
    assert agg.refusal_correct is False
    assert agg.false_refusals == 1


# ---------------------------------------------------------------------------
# apply_gates threshold boundaries
# ---------------------------------------------------------------------------


def _agg(**overrides: object) -> AggregateMetrics:
    """A passing AggregateMetrics with selective overrides for boundary tests."""
    base: dict[str, object] = {
        "recall_at_10": 0.90,
        "mrr": 0.80,
        "faithfulness": 0.90,
        "answer_relevance": 0.90,
        "citation_precision": 0.95,
        "citation_recall": 0.90,
        "citation_validity": 1.00,
        "refusal_correct": True,
        "answerable_count": 45,
        "refusal_count": 5,
        "refusals_correct": 5,
        "false_refusals": 0,
        "total_citations": 50,
        "invalid_citations": 0,
    }
    base.update(overrides)
    return AggregateMetrics(**base)  # type: ignore[arg-type]


def test_gates_all_pass() -> None:
    passed, gates = apply_gates(_agg())
    assert passed is True
    assert all(g.passed for g in gates.values())


def test_gate_recall_just_pass_and_just_fail() -> None:
    passed, _ = apply_gates(_agg(recall_at_10=RECALL_AT_10_MIN))
    assert passed is True
    passed, gates = apply_gates(_agg(recall_at_10=RECALL_AT_10_MIN - 0.01))
    assert passed is False
    assert gates["recall@10"].passed is False


def test_gate_mrr_boundary() -> None:
    assert apply_gates(_agg(mrr=MRR_MIN))[0] is True
    assert apply_gates(_agg(mrr=MRR_MIN - 0.001))[0] is False


def test_gate_faithfulness_boundary() -> None:
    assert apply_gates(_agg(faithfulness=FAITHFULNESS_MIN))[0] is True
    assert apply_gates(_agg(faithfulness=FAITHFULNESS_MIN - 0.001))[0] is False


def test_gate_answer_relevance_boundary() -> None:
    assert apply_gates(_agg(answer_relevance=ANSWER_RELEVANCE_MIN))[0] is True
    assert apply_gates(_agg(answer_relevance=ANSWER_RELEVANCE_MIN - 0.001))[0] is False


def test_gate_citation_precision_boundary() -> None:
    assert apply_gates(_agg(citation_precision=CITATION_PRECISION_MIN))[0] is True
    assert apply_gates(_agg(citation_precision=CITATION_PRECISION_MIN - 0.001))[0] is False


def test_gate_citation_validity_is_hard_equality() -> None:
    # Exactly 1.00 passes; anything below fails the hard gate.
    assert apply_gates(_agg(citation_validity=CITATION_VALIDITY_EXACT))[0] is True
    passed, gates = apply_gates(_agg(citation_validity=0.999))
    assert passed is False
    assert gates["citation_validity"].passed is False


def test_gate_refusal_hard() -> None:
    passed, gates = apply_gates(_agg(refusal_correct=False))
    assert passed is False
    assert gates["refusal_correctness"].passed is False


def test_citation_recall_is_report_only_not_gating() -> None:
    # Citation recall below threshold must NOT fail the overall gate.
    passed, gates = apply_gates(_agg(citation_recall=0.10))
    assert passed is True
    assert gates["citation_recall"].gating is False
    assert gates["citation_recall"].passed is False
