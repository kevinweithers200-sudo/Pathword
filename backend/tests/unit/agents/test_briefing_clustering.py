"""Unit tests for the pure document clustering (``app.agents.briefing_clustering``)."""

from __future__ import annotations

import uuid

from app.agents.briefing_clustering import (
    MAX_CLUSTERS,
    cluster_documents,
    cosine_similarity,
)


def _basis(dim: int, i: int) -> list[float]:
    """The i-th standard basis vector in ``dim`` dimensions (orthogonal to the others)."""
    v = [0.0] * dim
    v[i] = 1.0
    return v


def test_cosine_similarity() -> None:
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0
    assert cosine_similarity([1.0, 0.0], [0.0, 0.0]) == 0.0  # zero vector -> 0


def test_similar_docs_cluster_orthogonal_docs_separate() -> None:
    a1, a2, b1 = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    items = [
        (a1, [1.0, 0.0, 0.0]),
        (a2, [0.99, 0.14, 0.0]),  # cosine ~0.99 with a1 -> linked
        (b1, [0.0, 1.0, 0.0]),  # orthogonal -> separate
    ]
    clusters = cluster_documents(items)
    assert len(clusters) == 2
    assert {a1, a2} == set(clusters[0].document_ids)  # largest first
    assert clusters[1].document_ids == [b1]
    assert len(clusters[0].centroid) == 3


def test_single_linkage_chaining() -> None:
    """A-B linked and B-C linked puts A, B, C in one cluster even if A-C are not linked."""
    a, b, c = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    items = [
        (a, [1.0, 0.0]),
        (b, [0.92, 0.39]),  # ~0.92 with a
        (c, [0.7, 0.71]),  # ~0.91 with b, ~0.70 with a (< threshold)
    ]
    clusters = cluster_documents(items)
    assert len(clusters) == 1
    assert {a, b, c} == set(clusters[0].document_ids)


def test_caps_at_max_clusters_with_other_bucket() -> None:
    """More than MAX_CLUSTERS orthogonal docs collapse the tail into one 'other' cluster."""
    dim = 16
    n = MAX_CLUSTERS + 2  # 14 orthogonal singletons
    items = [(uuid.uuid4(), _basis(dim, i)) for i in range(n)]
    clusters = cluster_documents(items)
    assert len(clusters) == MAX_CLUSTERS
    assert clusters[-1].is_other is True
    # The other bucket absorbed the (n - (MAX_CLUSTERS - 1)) tail singletons.
    assert len(clusters[-1].document_ids) == n - (MAX_CLUSTERS - 1)
    assert sum(len(c.document_ids) for c in clusters) == n


def test_empty_input() -> None:
    assert cluster_documents([]) == []
