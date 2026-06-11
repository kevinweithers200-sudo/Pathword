"""The §12.4.2 gate threshold table + ``apply_gates`` (RAG suite).

The thresholds are transcribed VERBATIM from the canonical §12.4.2 table. Each gate
is either:

- a numeric minimum (``>=``),
- the hard ``citation_validity == 1.00`` equality gate, or
- the boolean ``refusal_correct`` gate (all expectRefusal refused + 0 false refusals).

``citation_recall`` is REPORT-ONLY (non-gating, §12.4.2) — it is reported with its
threshold for visibility but never contributes to the pass/fail verdict.

``apply_gates`` returns ``(passed, per_gate)`` where ``per_gate`` maps each gate name
to ``{value, threshold, op, passed, gating}`` so the CLI can print a table and the
pytest wrapper can surface exactly which gate missed (with its value) in the
assertion message.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.evals.metrics import AggregateMetrics

# Hard numeric minimums (>=), VERBATIM from §12.4.2.
RECALL_AT_10_MIN = 0.80
MRR_MIN = 0.60
FAITHFULNESS_MIN = 0.85
ANSWER_RELEVANCE_MIN = 0.85
CITATION_PRECISION_MIN = 0.90
# Report-only (non-gating) threshold for citation recall (§12.4.2).
CITATION_RECALL_MIN = 0.80
# Hard equality gate.
CITATION_VALIDITY_EXACT = 1.00


@dataclass(frozen=True, slots=True)
class GateResult:
    """One gate's outcome for the report / CLI table."""

    name: str
    value: float | bool
    threshold: float | bool
    op: str  # ">=", "==", or "bool"
    passed: bool
    gating: bool  # False for the report-only citation-recall gate

    def as_dict(self) -> dict[str, object]:
        return {
            "value": self.value if isinstance(self.value, bool) else round(self.value, 4),
            "threshold": self.threshold,
            "op": self.op,
            "passed": self.passed,
            "gating": self.gating,
        }


def apply_gates(agg: AggregateMetrics) -> tuple[bool, dict[str, GateResult]]:
    """Apply the §12.4.2 thresholds to ``agg``; return ``(passed, per_gate)``.

    ``passed`` is True iff every GATING gate passes (the report-only citation-recall
    gate never affects ``passed``). ``per_gate`` carries every gate (gating and
    report-only) for the table.
    """
    gates: dict[str, GateResult] = {}

    def _min(name: str, value: float, threshold: float, *, gating: bool = True) -> None:
        gates[name] = GateResult(
            name=name,
            value=value,
            threshold=threshold,
            op=">=",
            passed=value >= threshold,
            gating=gating,
        )

    _min("recall@10", agg.recall_at_10, RECALL_AT_10_MIN)
    _min("mrr", agg.mrr, MRR_MIN)
    _min("faithfulness", agg.faithfulness, FAITHFULNESS_MIN)
    _min("answer_relevance", agg.answer_relevance, ANSWER_RELEVANCE_MIN)
    _min("citation_precision", agg.citation_precision, CITATION_PRECISION_MIN)
    # Report-only (non-gating).
    _min("citation_recall", agg.citation_recall, CITATION_RECALL_MIN, gating=False)

    # Hard equality gate (== 1.00).
    gates["citation_validity"] = GateResult(
        name="citation_validity",
        value=agg.citation_validity,
        threshold=CITATION_VALIDITY_EXACT,
        op="==",
        passed=agg.citation_validity == CITATION_VALIDITY_EXACT,
        gating=True,
    )

    # Boolean refusal-correctness gate (5/5 refused + 0 false refusals).
    gates["refusal_correctness"] = GateResult(
        name="refusal_correctness",
        value=agg.refusal_correct,
        threshold=True,
        op="bool",
        passed=agg.refusal_correct,
        gating=True,
    )

    passed = all(g.passed for g in gates.values() if g.gating)
    return passed, gates


__all__ = [
    "RECALL_AT_10_MIN",
    "MRR_MIN",
    "FAITHFULNESS_MIN",
    "ANSWER_RELEVANCE_MIN",
    "CITATION_PRECISION_MIN",
    "CITATION_RECALL_MIN",
    "CITATION_VALIDITY_EXACT",
    "GateResult",
    "apply_gates",
]
