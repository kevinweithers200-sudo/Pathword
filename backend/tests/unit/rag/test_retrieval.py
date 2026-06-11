"""Unit tests for hybrid retrieval — pure, no DB, no OpenAI (P3.2).

Two concerns, both offline:

1. **RRF fusion math** (:func:`app.rag.retrieval.rrf_fuse`) — the reference Python
   implementation that mirrors the SQL's
   ``COALESCE(1.0/(60+vrank),0) + COALESCE(1.0/(60+frank),0)`` fusion. We assert the
   exact ``1/(60+rank)`` term values, the cross-arm summation, that a chunk ranked #1
   in *both* arms beats one ranked #1 in only one arm, the single-arm case, and the
   deterministic ``chunk_id`` tie-break.

2. **SQL / filter composition** — that the one canonical statement carries every §5.5
   structural element (the ``filtered_docs`` pre-filter with status + latest-version
   anti-join + each metadata filter, both index-friendly arms, the RRF fusion, the
   fused-top-k truncation) and that the query vector / query text are *bound
   parameters* (never interpolated). Plus the ``_qvec_literal`` dimension guard.
"""

from __future__ import annotations

import uuid
from datetime import datetime

import pytest

from app.llm.models import EMBEDDING_DIMENSIONS
from app.rag.retrieval import (
    _HYBRID_SQL,
    EF_SEARCH,
    FTS_K,
    FUSED_K,
    RRF_K,
    VECTOR_K,
    RetrievalCandidate,
    RetrievalFilters,
    _qvec_literal,
    max_vector_score,
    rrf_fuse,
)

# Fixed, sortable chunk ids so tie-break assertions are deterministic. uuid4 values
# are compared by their .bytes in rrf_fuse, so we pin explicit ascending ids here.
ID_A = uuid.UUID("00000000-0000-0000-0000-0000000000aa")
ID_B = uuid.UUID("00000000-0000-0000-0000-0000000000bb")
ID_C = uuid.UUID("00000000-0000-0000-0000-0000000000cc")
ID_D = uuid.UUID("00000000-0000-0000-0000-0000000000dd")


# ---------------------------------------------------------------------------
# RRF fusion math on FIXED ranks.
# ---------------------------------------------------------------------------


def test_rrf_term_value_for_rank_one() -> None:
    """A chunk ranked #1 in one arm only scores exactly 1/(60+1)."""
    fused = rrf_fuse([ID_A], [], k=60)
    assert fused == [(ID_A, pytest.approx(1.0 / 61))]


def test_rrf_sums_both_arms_for_shared_chunk() -> None:
    """A chunk present in both arms sums both arms' 1/(k+rank) terms."""
    # ID_A: vector rank 1 + fts rank 2 -> 1/61 + 1/62.
    fused = dict(rrf_fuse([ID_A], [ID_B, ID_A], k=60))
    assert fused[ID_A] == pytest.approx(1.0 / 61 + 1.0 / 62)
    # ID_B appears only in fts at rank 1 -> 1/61.
    assert fused[ID_B] == pytest.approx(1.0 / 61)


def test_rrf_rank_one_in_both_beats_rank_one_in_one_arm() -> None:
    """#1-in-both-arms outranks #1-in-a-single-arm (the core RRF property).

    ID_A is rank 1 in BOTH arms (2/61); ID_B is rank 1 in the vector arm only but
    rank 2 in fts, ID_C is rank 1 in fts only but rank 2 in vector. A must win.
    """
    vector_ranked = [ID_A, ID_C]  # A=1, C=2
    fts_ranked = [ID_A, ID_B]  # A=1, B=2
    fused = rrf_fuse(vector_ranked, fts_ranked, k=60)
    order = [cid for cid, _ in fused]
    assert order[0] == ID_A
    # A's score is 2/61; the others are 1/61 + 1/62 < 2/61.
    top_score = dict(fused)[ID_A]
    assert top_score == pytest.approx(2.0 / 61)
    assert top_score > dict(fused)[ID_B]
    assert top_score > dict(fused)[ID_C]


def test_rrf_single_arm_chunk_gets_only_that_arm_term() -> None:
    """A chunk in exactly one arm contributes only that arm's term (no phantom)."""
    fused = dict(rrf_fuse([ID_A, ID_B], [ID_A], k=60))
    # ID_B is vector-only at rank 2.
    assert fused[ID_B] == pytest.approx(1.0 / 62)
    # And it is strictly below ID_A which is in both.
    assert fused[ID_B] < fused[ID_A]


def test_rrf_ordering_is_full_descending_by_score() -> None:
    """The returned list is sorted by fused score descending."""
    # vector: A(1) B(2) C(3); fts: C(1) B(2) D(3)
    fused = rrf_fuse([ID_A, ID_B, ID_C], [ID_C, ID_B, ID_D], k=60)
    scores = [s for _, s in fused]
    assert scores == sorted(scores, reverse=True)
    # C is 1/63 + 1/61, B is 1/62 + 1/62, both beat the single-arm A (1/61) ...
    expected = {
        ID_A: 1 / 61,
        ID_B: 1 / 62 + 1 / 62,
        ID_C: 1 / 63 + 1 / 61,
        ID_D: 1 / 63,
    }
    got = dict(fused)
    for cid, val in expected.items():
        assert got[cid] == pytest.approx(val)
    # B (0.03226) and C (0.03227) top; A and D trail.
    assert {fused[0][0], fused[1][0]} == {ID_B, ID_C}
    assert {fused[2][0], fused[3][0]} == {ID_A, ID_D}


def test_rrf_tie_break_is_chunk_id_ascending() -> None:
    """Equal scores break ties by chunk_id ascending (deterministic) — matches the
    SQL's ``ORDER BY rrf_score DESC, chunk_id``."""
    # ID_B and ID_A both appear at vector rank 1 in two *separate* fusions would be
    # odd; instead give both the SAME score by symmetric single-arm rank-1 hits.
    # vector: [ID_B] (rank1 -> 1/61); fts: [ID_A] (rank1 -> 1/61). Equal scores.
    fused = rrf_fuse([ID_B], [ID_A], k=60)
    assert dict(fused)[ID_A] == pytest.approx(dict(fused)[ID_B])
    # Tie-break: ID_A (.bytes lower) comes first.
    assert [cid for cid, _ in fused] == [ID_A, ID_B]


def test_rrf_default_k_is_60() -> None:
    """The default k matches the documented RRF_K (literature default)."""
    assert RRF_K == 60
    fused = rrf_fuse([ID_A], [])  # no explicit k
    assert fused == [(ID_A, pytest.approx(1.0 / 61))]


def test_rrf_empty_arms_returns_empty() -> None:
    assert rrf_fuse([], []) == []


def test_rrf_rejects_duplicate_ids_within_an_arm() -> None:
    """Duplicate ids in one arm would silently inflate that chunk's score by summing
    multiple 1/(k+rank) terms; the reference impl asserts de-duplicated rank lists."""
    with pytest.raises(AssertionError, match="vector_ranked has duplicate ids"):
        rrf_fuse([ID_A, ID_A], [ID_B])
    with pytest.raises(AssertionError, match="fts_ranked has duplicate ids"):
        rrf_fuse([ID_A], [ID_B, ID_B])


def test_rrf_larger_k_compresses_score_gaps() -> None:
    """A larger k makes adjacent-rank score differences smaller (sanity on the
    1/(k+rank) shape) — k=60 is the chosen balance."""
    small_k = dict(rrf_fuse([ID_A, ID_B], [], k=1))
    large_k = dict(rrf_fuse([ID_A, ID_B], [], k=600))
    gap_small = small_k[ID_A] - small_k[ID_B]
    gap_large = large_k[ID_A] - large_k[ID_B]
    assert gap_large < gap_small


# ---------------------------------------------------------------------------
# Budget / parameter constants (mirror §6.3.2).
# ---------------------------------------------------------------------------


def test_budget_constants_match_spec() -> None:
    assert VECTOR_K == 24
    assert FTS_K == 24
    assert FUSED_K == 24
    assert RRF_K == 60
    # ef_search must comfortably exceed the per-arm LIMIT for recall (§6.3).
    assert EF_SEARCH >= VECTOR_K
    assert EF_SEARCH == 80


# ---------------------------------------------------------------------------
# SQL / filter composition — structural assertions on the one canonical statement.
# ---------------------------------------------------------------------------


def _sql_text() -> str:
    return str(_HYBRID_SQL)


def test_sql_has_filtered_docs_prefilter_with_status_and_latest_version() -> None:
    """``filtered_docs`` enforces status='processed' + the latest-version anti-join
    (the §5.5 metadata pre-filter CTE)."""
    sql = _sql_text()
    assert "filtered_docs" in sql
    assert "d.status = 'processed'" in sql
    # Latest-version anti-join on supersedes (§6.3.1).
    assert "NOT EXISTS" in sql
    assert "supersedes_document_id" in sql


def test_sql_pushes_every_metadata_filter_into_the_prefilter() -> None:
    """All structured filters + topic EXISTS appear, each guarded by IS NULL so a
    None disables it — pushed into BOTH arms via the shared CTE (§6.3.1).

    The multi-value filters (``doc_types``, ``competitor_ids``, ``topic_ids`` per
    §6.3.4) match with ``= ANY(...)`` over a bound array; the date range stays scalar.
    The ``IS NULL`` guard is itself CAST so asyncpg can infer the array param's type.
    """
    sql = _sql_text()
    # doc_types -> ANY over the enum array; IS NULL branch is CAST for type inference.
    assert "CAST(:doc_types AS doc_type[]) IS NULL" in sql
    assert "d.doc_type = ANY(CAST(:doc_types AS doc_type[]))" in sql
    # competitor_ids -> ANY over a uuid array.
    assert "CAST(:competitor_ids AS uuid[]) IS NULL" in sql
    assert "d.competitor_id = ANY(CAST(:competitor_ids AS uuid[]))" in sql
    # date range stays scalar (§6.3.4 emits date_from/date_to singular).
    assert "d.published_at >= CAST(:date_from AS timestamptz)" in sql
    assert "d.published_at < CAST(:date_to AS timestamptz)" in sql
    # topic_ids -> ANY over a uuid array inside the document_topics EXISTS.
    assert "document_topics dt" in sql
    assert "dt.topic_id = ANY(CAST(:topic_ids AS uuid[]))" in sql


def test_sql_vector_arm_orders_by_cosine_distance_with_limit() -> None:
    """Vector arm: top-k by ``embedding <=> qvec`` cosine distance, row_number rank."""
    sql = _sql_text()
    assert "vector_hits" in sql
    assert "dc.embedding <=> CAST(:qvec AS vector(1536))" in sql
    assert "row_number() OVER (ORDER BY dc.embedding <=> CAST(:qvec AS vector(1536)))" in sql
    assert "LIMIT :vector_k" in sql


def test_sql_fts_arm_uses_websearch_tsquery_and_ts_rank_cd() -> None:
    """FTS arm: gated by ``tsv @@ websearch_to_tsquery`` and ranked by ts_rank_cd."""
    sql = _sql_text()
    assert "fts_hits" in sql
    assert "dc.tsv @@ websearch_to_tsquery('english', :qtext)" in sql
    assert "ts_rank_cd(dc.tsv, websearch_to_tsquery('english', :qtext))" in sql
    assert "LIMIT :fts_k" in sql


def test_sql_fuses_with_rrf_full_outer_join_and_truncates() -> None:
    """Fusion is a FULL OUTER JOIN with ``1/(k+rank)`` summed, truncated to fused_k."""
    sql = _sql_text()
    assert "FULL OUTER JOIN fts_hits f USING (id)" in sql
    assert "COALESCE(1.0 / (:rrf_k + v.rnk), 0)" in sql
    assert "+ COALESCE(1.0 / (:rrf_k + f.rnk), 0) AS rrf_score" in sql
    assert "ORDER BY fu.rrf_score DESC, fu.chunk_id" in sql
    assert "LIMIT :fused_k" in sql


def test_sql_binds_query_inputs_as_parameters_never_interpolated() -> None:
    """The query text and vector reach the DB only as bound params (:qtext / :qvec).

    Guards the injection-safety requirement: ``websearch_to_tsquery(:qtext)`` and
    ``CAST(:qvec AS vector(1536))`` are bind markers, and SQLAlchemy reports them as
    the statement's bind params — so no user string is concatenated into the SQL.
    """
    sql = _sql_text()
    assert "websearch_to_tsquery('english', :qtext)" in sql
    assert "CAST(:qvec AS vector(1536))" in sql
    # SQLAlchemy parsed these as real bind parameters.
    bind_keys = set(_HYBRID_SQL._bindparams.keys())
    assert {
        "qtext",
        "qvec",
        "doc_types",
        "competitor_ids",
        "topic_ids",
        "date_from",
        "date_to",
    } <= bind_keys


def test_sql_selects_display_fields_for_search_rendering() -> None:
    """The outer SELECT joins back to documents for the /search display fields and
    LEFT JOINs competitors to resolve the §7.4.4 ``competitorName``."""
    sql = _sql_text()
    for field in ("dc.document_id", "dc.text", "dc.section_path", "d.doc_type", "d.title", "d.url"):
        assert field in sql, field
    assert "d.published_at" in sql
    assert "d.competitor_id" in sql
    # §7.4.4 additions: chunk_index (chunkIndex) and the resolved competitor name.
    assert "dc.chunk_index" in sql
    assert "c.name AS competitor_name" in sql
    # LEFT JOIN so a document with no competitor still returns (competitor_name NULL).
    assert "LEFT JOIN competitors c ON c.id = d.competitor_id" in sql


# ---------------------------------------------------------------------------
# _qvec_literal — pgvector text literal + dimension guard.
# ---------------------------------------------------------------------------


def test_qvec_literal_formats_bracketed_csv() -> None:
    out = _qvec_literal([1.0, 2.5, -3.0] + [0.0] * (EMBEDDING_DIMENSIONS - 3))
    assert out.startswith("[1.0,2.5,-3.0,")
    assert out.endswith("]")
    # 1536 comma-separated floats -> 1535 commas.
    assert out.count(",") == EMBEDDING_DIMENSIONS - 1


def test_qvec_literal_rejects_wrong_dimensionality() -> None:
    with pytest.raises(ValueError, match="expected"):
        _qvec_literal([0.1, 0.2, 0.3])


# ---------------------------------------------------------------------------
# RetrievalFilters — array-shaped multi-value filters (§6.3.4 contract).
# ---------------------------------------------------------------------------


def test_retrieval_filters_default_to_none() -> None:
    f = RetrievalFilters()
    assert f.doc_types is None
    assert f.competitor_ids is None
    assert f.topic_ids is None
    assert f.date_from is None
    assert f.date_to is None


def test_retrieval_filters_hold_multi_value_tuples() -> None:
    """The §6.3.4 contract: doc_types / competitor_ids / topic_ids are arrays."""
    cid = uuid.uuid4()
    tid = uuid.uuid4()
    f = RetrievalFilters(
        doc_types=("regulatory_announcement", "earnings_call"),
        competitor_ids=(cid,),
        topic_ids=(tid,),
    )
    assert f.doc_types == ("regulatory_announcement", "earnings_call")
    assert f.competitor_ids == (cid,)
    assert f.topic_ids == (tid,)


def test_retrieval_filters_are_hashable() -> None:
    """Tuples (not lists) keep the frozen dataclass hashable — needed for caching /
    use as dict keys and to honor ``frozen=True``."""
    f = RetrievalFilters(doc_types=("press_release",), competitor_ids=(uuid.uuid4(),))
    assert hash(f) == hash(f)
    assert len({f, f}) == 1


def test_retrieval_filters_single_element_tuple_is_the_search_adapter_shape() -> None:
    """P3.3's /search converts its singular ``docType`` into a 1-tuple; a single
    element is valid and the SQL's ANY() treats it like scalar equality."""
    f = RetrievalFilters(doc_types=("regulatory_announcement",))
    assert f.doc_types == ("regulatory_announcement",)
    assert len(f.doc_types) == 1


# ---------------------------------------------------------------------------
# RetrievalCandidate.vector_score + max_vector_score — refusal-policy accessor
# (§6.5.3). vector_score is None for FTS-only hits; max_vector_score is None-safe.
# ---------------------------------------------------------------------------


def _candidate(*, distance: float | None) -> RetrievalCandidate:
    """A minimal RetrievalCandidate with a given vector distance (other fields are
    placeholders — only ``distance``/``vector_score`` matter for these tests)."""
    return RetrievalCandidate(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        text="placeholder chunk text",
        chunk_index=0,
        section_path="Body",
        doc_type="press_release",
        title="t",
        url=None,
        published_at=datetime(2026, 1, 1),
        competitor_id=None,
        competitor_name=None,
        rrf_score=0.1,
        vector_rank=None if distance is None else 1,
        fts_rank=1 if distance is None else None,
        distance=distance,
        fts_rank_score=0.5 if distance is None else None,
    )


def test_vector_score_is_one_minus_distance() -> None:
    """distance 0.3 -> similarity 0.7 (vector_score = 1 - cosine_distance)."""
    assert _candidate(distance=0.3).vector_score == pytest.approx(0.7)


def test_vector_score_is_none_for_fts_only_hit() -> None:
    """An FTS-only hit (distance is None) yields vector_score None — the hazard the
    §6.5.3 refusal check must guard against."""
    assert _candidate(distance=None).vector_score is None


def test_max_vector_score_picks_best_ignoring_none() -> None:
    """Mixed None / values -> the max of the present vector scores."""
    results = [
        _candidate(distance=0.3),  # score 0.7
        _candidate(distance=None),  # None (ignored)
        _candidate(distance=0.1),  # score 0.9 (the max)
    ]
    assert max_vector_score(results) == pytest.approx(0.9)


def test_max_vector_score_all_none_is_zero() -> None:
    """An all-FTS result set has no vector score -> 0.0 (safe sub-threshold), not a
    crash on ``max`` of an empty/None sequence."""
    results = [_candidate(distance=None), _candidate(distance=None)]
    assert max_vector_score(results) == 0.0


def test_max_vector_score_empty_is_zero() -> None:
    """No candidates at all -> 0.0 (reads as zero vector confidence)."""
    assert max_vector_score([]) == 0.0
