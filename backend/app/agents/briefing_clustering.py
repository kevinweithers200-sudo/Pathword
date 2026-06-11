"""Pure document clustering for ``summarization_agent`` (§4.3, the ``cluster`` node).

Groups the window's documents into "stories" by their mean chunk-embedding vectors,
with NO LLM (the gpt-5-mini call only LABELS each resulting cluster). §4.3 specifies
agglomerative clustering at cosine-similarity threshold 0.82; the MVP form here is
**single-linkage connected components** at that threshold (deterministic, order-
independent, stdlib-only — no numpy/sklearn): two documents are linked when their mean
embeddings are within the threshold, and each connected component is one story.

Caps at :data:`MAX_CLUSTERS` by document count (§4.3): when more components exist, the
largest ``MAX_CLUSTERS - 1`` are kept and the remainder roll into one ``is_other``
"other notable items" cluster.
"""

from __future__ import annotations

import math
import uuid
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

#: §4.3 cosine-similarity link threshold for the agglomerative clustering.
CLUSTER_THRESHOLD = 0.82
#: §4.3 cap on the number of story clusters (the remainder rolls into "other").
MAX_CLUSTERS = 12


@dataclass(frozen=True, slots=True)
class DocCluster:
    """One story cluster: its member documents + the mean (centroid) vector."""

    document_ids: list[uuid.UUID]
    centroid: list[float]
    is_other: bool = field(default=False)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity of two equal-length vectors (0.0 if either is a zero vector)."""
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _centroid(vectors: list[Sequence[float]]) -> list[float]:
    """Element-wise mean of a non-empty list of equal-length vectors."""
    n = len(vectors)
    dim = len(vectors[0])
    return [sum(v[i] for v in vectors) / n for i in range(dim)]


class _UnionFind:
    def __init__(self, n: int) -> None:
        self._parent = list(range(n))

    def find(self, x: int) -> int:
        while self._parent[x] != x:
            self._parent[x] = self._parent[self._parent[x]]
            x = self._parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self._parent[rb] = ra


def cluster_documents(
    items: Sequence[tuple[uuid.UUID, Sequence[float]]],
    *,
    threshold: float = CLUSTER_THRESHOLD,
    max_clusters: int = MAX_CLUSTERS,
) -> list[DocCluster]:
    """Cluster ``(document_id, mean_embedding)`` items into story clusters (§4.3).

    Single-linkage connected components at cosine ``threshold``; clusters are returned
    largest-first. When more than ``max_clusters`` components exist, the largest
    ``max_clusters - 1`` are kept and the rest are merged into one ``is_other`` cluster.
    """
    n = len(items)
    if n == 0:
        return []

    uf = _UnionFind(n)
    for i in range(n):
        for j in range(i + 1, n):
            if cosine_similarity(items[i][1], items[j][1]) >= threshold:
                uf.union(i, j)

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[uf.find(i)].append(i)

    clusters = [
        DocCluster(
            document_ids=[items[i][0] for i in idxs],
            centroid=_centroid([list(items[i][1]) for i in idxs]),
        )
        for idxs in groups.values()
    ]
    clusters.sort(key=lambda c: len(c.document_ids), reverse=True)

    if len(clusters) <= max_clusters:
        return clusters

    head = clusters[: max_clusters - 1]
    tail = clusters[max_clusters - 1 :]
    other_doc_ids = [d for c in tail for d in c.document_ids]
    other = DocCluster(
        document_ids=other_doc_ids,
        centroid=_centroid([c.centroid for c in tail]),
        is_other=True,
    )
    return [*head, other]


__all__ = [
    "CLUSTER_THRESHOLD",
    "MAX_CLUSTERS",
    "DocCluster",
    "cosine_similarity",
    "cluster_documents",
]
