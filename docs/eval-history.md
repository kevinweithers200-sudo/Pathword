# Eval history (RAG suite, §12.4)

Appended by the full RAG eval run (`scripts/eval_rag.py --gate`, §12.4.3). Each row
is one full run over the 50-question golden set (`backend/tests/evals/datasets/golden_questions.jsonl`),
so regressions are diffable in review. Gate thresholds (§12.4.2): recall@10 ≥ 0.80,
MRR ≥ 0.60, faithfulness ≥ 0.85, answer-relevance ≥ 0.85, citation-precision ≥ 0.90,
citation-validity == 1.00, refusal-correctness 5/5 + 0 false refusals; citation-recall
≥ 0.80 is report-only (non-gating).

| Date | Git SHA | Rubric | recall@10 | MRR | Faithful. | Ans.Rel. | Cite Prec. | Cite Recall (RO) | Cite Valid. | Refusal (5/5+0 false) | Gates | Cost (USD) | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-06-11 | 50ce93d | rag-judge-v1 | 1.0000 | 0.9667 | 0.9114 | 0.6333 | 0.6875 | 0.2222 | 1.0000 | no (5/5 correct refusals, 30 false refusals) | FAIL | 0.2968 | P3.8 first gated run. Retrieval gates pass with margin; faithfulness + validity pass. Answer-relevance / citation-precision / refusal-correctness FAIL because **96/150 live docs have `competitor_id = NULL`** (P2.9 enrichment degradation) → the `research_agent` competitor pre-filter starves correctly-retrieved gold docs → 30 false refusals on competitor-named questions. Unfiltered retrieval is perfect (recall@10 = 1.00). Real corpus-quality gap; fix (re-link `competitor_id` from authoritative mock `competitor_name`) is a Phase-6 operational task, out of P3.8 scope. See §12.4.3 "Finding (P3.8)". |
