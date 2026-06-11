"""Versioned LLM-judge rubric prompts + verdict schemas for the RAG eval (§12.4.2).

These prompts are the eval's measuring instrument: faithfulness, answer relevance,
and citation precision are LLM-as-judge (gpt-5, the §4 SYNTHESIS role) — NEVER the
same call that produced the answer. The rubrics are **versioned in git here** so
metric drift is attributable to pipeline changes, not silent rubric edits (§6.5.4).

Scoring is rubric-anchored per §12.4.2: each judged unit (claim / sentence /
citation) gets a 0 / 0.5 / 1 verdict, and the metric is the mean. The judge is a
reasoning model, so "temperature 0" (§12.4.2) is satisfied by the provider omitting
temperature on reasoning models — determinism comes from ``reasoning_effort`` +
strict structured output, not a temperature knob (plan amendment, §12.4.2).

Colocation note (plan amendment): the plan named ``backend/app/rag/prompts.py`` as
the judge-prompt home, but prompts in this codebase are colocated with their
consumer (``app/agents/prompts/``, ``app/rag/prompts.py``), so the EVAL judge
prompts live with the eval harness here in ``app/evals/prompts.py``.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

# A version stamp embedded in the report so a rubric change is visible in eval
# history. Bump on ANY semantic change to a rubric below.
JUDGE_RUBRIC_VERSION = "rag-judge-v1"


# ---------------------------------------------------------------------------
# Faithfulness — is every claim in the answer supported by its cited chunks?
# ---------------------------------------------------------------------------

FAITHFULNESS_SYSTEM = """\
You are a strict grounding judge for a financial-intelligence RAG system. You decide \
whether each factual claim in an ANSWER is supported by the EVIDENCE chunks that the \
answer cited. You judge ONLY grounding (entailment by the evidence), never whether a \
claim is true in the real world and never style.

Procedure:
1. Decompose the ANSWER into its distinct factual claims (atomic assertions: a launch, \
an acquisition, a figure, a date, a named product, an executive appointment, a \
regulator action). Ignore pure transition phrases, hedges, and the sentence \
"Not found in monitored sources." (those are not factual claims).
2. For each claim, assign a support score against the EVIDENCE:
   - 1.0  = fully supported: the evidence states the claim (allowing paraphrase).
   - 0.5  = partially supported: the gist is in the evidence but a detail (a number, a \
date, a name) is added, altered, or not present in the evidence.
   - 0.0  = unsupported: the evidence does not state the claim, or contradicts it.
3. A claim explicitly marked "[unverified]" in the answer is the system honestly \
flagging it; score such a claim on the same rubric (do not auto-fail it).

Return one verdict object per claim with the claim text, the score, and a one-line \
reason. If the answer is a refusal with no factual claims, return an empty claims list.\
"""


def build_faithfulness_prompt(question: str, answer: str, evidence: str) -> str:
    """User prompt for the faithfulness judge: question + answer + cited evidence."""
    return (
        f"QUESTION:\n{question}\n\n"
        f"ANSWER (to grade for grounding):\n{answer}\n\n"
        f"EVIDENCE (the chunks the answer cited; each block is one cited chunk):\n"
        f"{evidence}\n"
    )


class ClaimVerdict(BaseModel):
    """One claim's faithfulness verdict (0 / 0.5 / 1)."""

    claim: str = Field(description="The atomic factual claim extracted from the answer.")
    score: float = Field(description="Support score: 1.0 / 0.5 / 0.0.")
    reason: str = Field(description="One-line justification for the score.")


class FaithfulnessVerdict(BaseModel):
    """The faithfulness judge's full verdict: a list of per-claim scores."""

    claims: list[ClaimVerdict] = Field(
        default_factory=list,
        description="One entry per distinct factual claim; empty for a refusal.",
    )


# ---------------------------------------------------------------------------
# Answer relevance — does the answer address the question (vs the reference)?
# ---------------------------------------------------------------------------

ANSWER_RELEVANCE_SYSTEM = """\
You judge whether an ANSWER addresses the QUESTION, using a REFERENCE answer as the \
gold standard for what a correct response should convey. You judge relevance and \
correctness-of-focus, NOT writing style and NOT citation formatting.

Score the answer on this rubric:
- 1.0 = the answer directly addresses the question and conveys the key fact(s) in the \
reference answer (paraphrase is fine; extra correct context is fine).
- 0.5 = the answer is on-topic and partially addresses the question but misses or \
garbles a key fact from the reference, or answers only part of it.
- 0.0 = the answer does not address the question, answers a different question, or is \
empty / a refusal when the reference shows a real answer exists.

Return a single score (1.0 / 0.5 / 0.0) and a one-line reason.\
"""


def build_answer_relevance_prompt(question: str, reference_answer: str, answer: str) -> str:
    """User prompt for the answer-relevance judge: question + reference + answer."""
    return (
        f"QUESTION:\n{question}\n\n"
        f"REFERENCE ANSWER (gold — what a correct answer should convey):\n"
        f"{reference_answer}\n\n"
        f"ANSWER (to grade):\n{answer}\n"
    )


class AnswerRelevanceVerdict(BaseModel):
    """The answer-relevance judge's verdict (a single 0 / 0.5 / 1 score)."""

    score: float = Field(description="Relevance score: 1.0 / 0.5 / 0.0.")
    reason: str = Field(description="One-line justification for the score.")


# ---------------------------------------------------------------------------
# Citation precision — does each citation's chunk support its cited sentence?
# ---------------------------------------------------------------------------

CITATION_PRECISION_SYSTEM = """\
You judge citation precision for a RAG answer. You are given a list of CITATIONS; each \
has the sentence the citation is attached to (the SENTENCE), the verbatim QUOTE the \
system extracted, and the full CHUNK text the citation points to. For each citation, \
decide whether the cited chunk actually SUPPORTS the sentence it is attached to.

Score each citation:
- 1.0 = the chunk supports the sentence: the sentence's claim is stated by (entailed \
by) the chunk, and the quote is drawn from the chunk.
- 0.5 = the chunk is topically related and partially supports the sentence, but is \
missing a specific detail the sentence asserts.
- 0.0 = the chunk does not support the sentence (wrong fact, wrong entity, or \
unrelated), i.e. the citation is misattributed.

Return one verdict per citation in the SAME ORDER as given, each with its score and a \
one-line reason. If no citations are given, return an empty list.\
"""


def build_citation_precision_prompt(question: str, citations_block: str) -> str:
    """User prompt for the citation-precision judge: the rendered citation list."""
    return f"QUESTION:\n{question}\n\nCITATIONS (judge each in order):\n{citations_block}\n"


class CitationVerdict(BaseModel):
    """One citation's precision verdict (0 / 0.5 / 1)."""

    index: int = Field(description="1-based position of this citation in the input list.")
    score: float = Field(description="Support score: 1.0 / 0.5 / 0.0.")
    reason: str = Field(description="One-line justification for the score.")


class CitationPrecisionVerdict(BaseModel):
    """The citation-precision judge's full verdict: one entry per citation."""

    citations: list[CitationVerdict] = Field(
        default_factory=list,
        description="One entry per input citation, in order; empty if none given.",
    )


__all__ = [
    "JUDGE_RUBRIC_VERSION",
    "FAITHFULNESS_SYSTEM",
    "build_faithfulness_prompt",
    "ClaimVerdict",
    "FaithfulnessVerdict",
    "ANSWER_RELEVANCE_SYSTEM",
    "build_answer_relevance_prompt",
    "AnswerRelevanceVerdict",
    "CITATION_PRECISION_SYSTEM",
    "build_citation_precision_prompt",
    "CitationVerdict",
    "CitationPrecisionVerdict",
]
