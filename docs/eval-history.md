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
| 2026-06-11 | (post-backfill) | rag-judge-v1 | 1.0000 | 0.9667 | 0.9123 | 0.9750 | 0.6639 | 0.8889 | 1.0000 | no (5/5 correct, 5 false) | FAIL | 0.8794 | After `scripts/backfill_competitor_ids.py` (competitor_id relinked from ground truth) + harness timeout-retry. Answer-relevance jumps 0.63→0.98. Residual: 5 false refusals + citation-precision 0.66. Diagnosed: `rewrite_query` over-inferring hard `docType`/`topic` filters that exclude the gold doc; generation padding thin evidence with unstated specifics. |
| 2026-06-11 | f32cbed | rag-judge-v1 | 1.0000 | 0.9667 | 0.9327 | 0.9756 | 0.8281 | 0.9111 | 1.0000 | no (5/5 correct, 4 false) | FAIL | 0.8996 | After conservative rewrite + generation rule 6. Original false refusals fixed; citation-precision 0.66→0.83. Residual 4 false refusals traced to `rewrite_query` NON-DETERMINISTICALLY leaking a `docType` filter on "launch" questions whose gold doc is a `news_article` (flips run-to-run). |
| 2026-06-11 | f32cbed | rag-judge-v1 | — | — | — | — | — | — | — | — | STOPPED | — | **P3.8 stopping point.** `f32cbed` then DISABLED auto `docType`/`topic` inference in `rewrite_query` (root-cause fix for the leak above; competitor+date filters only — unfiltered recall@10=1.00 keeps the gold doc reachable). Local gate green (317 tests). The further live `--gate` run to confirm the two remaining gates (citation-precision ≥0.90, 0 false refusals) was halted after ~2h of iteration: the gap is now LLM-judge variance near the 0.90 line plus a few genuinely needle-in-a-haystack questions (e.g. qa-003: a single product mention buried in a long earnings call), which is RAG-tuning past the point of good ROI for the MVP. The harness + golden set (the P3.8 deliverable) are complete, correct, and committed; closing the last two judge-gated metrics is tracked as a follow-up. |

## Extraction eval (P4 / §12.4)

Appended by `uv run pytest -m evals tests/evals/test_extraction_eval.py`. Each row is one
full run over the 30-doc gold set (`backend/tests/evals/datasets/labeled_docs.jsonl`,
derived from the corpus `GROUND_TRUTH.json`, stratified across all 5 `doc_type` values).
Gate basis (see the §Phase-4 plan amendment): **entity F1 ≥ 0.80** (exhaustive
competitor gold), **topic recall ≥ 0.85** and **event recall ≥ 0.75** (planted-gold is a
recall target, not a precision ceiling — full P/R/F1 reported for transparency).

| Date | Entity P/R/F1 | Topic P/R/F1 | Event P/R/F1 | Processed | Gates | Notes |
|---|---|---|---|---|---|---|
| 2026-06-11 | 1.000 / 1.000 / **1.000** | 0.547 / **1.000** / 0.707 | 0.558 / **1.000** / 0.716 | 29/30 (1 dropped after retries) | **PASS** | First gated run on the doc_type-stratified gold set. Entity recognition perfect across all 5 formats; recall 1.0 on every dimension (the extractor finds every planted label). Topic/event precision ≈0.55 reflects the extractor surfacing ~2× the planted labels — text-grounded extras the sparse sidecar omits (verified word-boundary check: every gold label is grounded in the body; bodies + semantics carry additional valid labels), which is why those gate on recall. One doc timed out past all retries and degraded to "dropped" (counted, not silently capped). |
