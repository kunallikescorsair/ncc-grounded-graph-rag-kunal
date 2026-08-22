"""Query-aware reranking of graph-expanded NCC evidence."""

from __future__ import annotations

import numpy as np

from ncc_grounded_graph_rag.retrieval.graph_reranker import (
    graph_provenance_score,
)
from ncc_grounded_graph_rag.retrieval.vector import (
    EmbeddingEncoder,
    FloatArray,
    VectorIndex,
)
from ncc_grounded_graph_rag.schemas.retrieval import (
    GraphContextEvidence,
    GraphContextSearchResponse,
)

DEFAULT_SEMANTIC_WEIGHT = 0.75


def _is_vector_seed(
    evidence: GraphContextEvidence,
) -> bool:
    """Return whether evidence is a direct vector seed."""
    return any(origin.source == "vector_seed" for origin in evidence.origins)


def _vector_seed_rank(
    evidence: GraphContextEvidence,
) -> int:
    """Return the best vector rank carried by evidence."""
    ranks = [origin.seed_rank for origin in evidence.origins if origin.source == "vector_seed"]

    if not ranks:
        raise ValueError("Evidence is not a vector seed")

    return min(ranks)


def _best_graph_seed_rank(
    evidence: GraphContextEvidence,
) -> int:
    """Return best originating seed rank for graph evidence."""
    ranks = [origin.seed_rank for origin in evidence.origins if origin.source != "vector_seed"]

    if not ranks:
        return 10**9

    return min(ranks)


def _normalize_query_embedding(
    embedding: FloatArray,
    expected_dimension: int,
) -> FloatArray:
    """Validate and normalize one query embedding."""
    array = np.asarray(
        embedding,
        dtype=np.float32,
    )

    if array.ndim != 1:
        raise ValueError("Query embedding must be one-dimensional")

    if array.shape[0] != expected_dimension:
        raise ValueError("Query embedding dimension does not match vector index")

    if not np.all(np.isfinite(array)):
        raise ValueError("Query embedding contains non-finite values")

    norm = float(np.linalg.norm(array))

    if norm == 0:
        raise ValueError("Query embedding is a zero vector")

    return np.asarray(
        array / norm,
        dtype=np.float32,
    )


def _semantic_score(
    cosine_similarity: float,
) -> float:
    """Map cosine similarity from [-1, 1] into [0, 1]."""
    bounded = max(
        -1.0,
        min(
            1.0,
            cosine_similarity,
        ),
    )

    return (bounded + 1.0) / 2.0


def _normalized_graph_score(
    evidence: GraphContextEvidence,
) -> float:
    """Compress graph provenance score into [0, 1)."""
    raw_score = graph_provenance_score(evidence)

    if raw_score <= 0.0:
        return 0.0

    return raw_score / (1.0 + raw_score)


class QueryAwareGraphContextReranker:
    """Combine semantic relevance with graph provenance."""

    def __init__(
        self,
        index: VectorIndex,
        encoder: EmbeddingEncoder,
        semantic_weight: float = (DEFAULT_SEMANTIC_WEIGHT),
    ) -> None:
        """Connect persisted NCC vectors to query-aware reranking."""
        if not 0.0 <= semantic_weight <= 1.0:
            raise ValueError("semantic_weight must be between 0 and 1")

        if encoder.model_name != index.model_name:
            raise ValueError("Query encoder model does not match the persisted vector index")

        if encoder.query_prefix != index.query_prefix:
            raise ValueError("Query encoder instruction does not match the persisted vector index")

        self._index = index
        self._encoder = encoder

        self._semantic_weight = semantic_weight

        self._graph_weight = 1.0 - semantic_weight

        self._row_by_record_id = {
            record_id: row_index for row_index, record_id in enumerate(index.record_ids)
        }

        self._query_embedding_cache: dict[
            str,
            FloatArray,
        ] = {}

    @property
    def semantic_weight(self) -> float:
        """Return weight assigned to semantic similarity."""
        return self._semantic_weight

    @property
    def graph_weight(self) -> float:
        """Return weight assigned to graph provenance."""
        return self._graph_weight

    def _query_embedding(
        self,
        query: str,
    ) -> FloatArray:
        """Return a cached normalized query embedding."""
        cached = self._query_embedding_cache.get(query)

        if cached is not None:
            return cached

        embedding = _normalize_query_embedding(
            self._encoder.encode_query(query),
            expected_dimension=(self._index.embedding_dimension),
        )

        self._query_embedding_cache[query] = embedding

        return embedding

    def _candidate_semantic_score(
        self,
        evidence: GraphContextEvidence,
        query_embedding: FloatArray,
    ) -> float:
        """Score one candidate against the user's query."""
        row_index = self._row_by_record_id.get(evidence.record_id)

        if row_index is None:
            raise ValueError(
                "Graph-context evidence is missing "
                "from the persisted vector index: "
                f"{evidence.record_id}"
            )

        document_embedding = self._index.embeddings[row_index]

        cosine_similarity = float(document_embedding @ query_embedding)

        return _semantic_score(cosine_similarity)

    def _combined_score(
        self,
        evidence: GraphContextEvidence,
        query_embedding: FloatArray,
    ) -> tuple[
        float,
        float,
        float,
    ]:
        """Return combined, semantic and graph scores."""
        semantic_score = self._candidate_semantic_score(
            evidence,
            query_embedding,
        )

        graph_score = _normalized_graph_score(evidence)

        combined_score = self._semantic_weight * semantic_score + self._graph_weight * graph_score

        return (
            combined_score,
            semantic_score,
            graph_score,
        )

    def rerank(
        self,
        response: GraphContextSearchResponse,
        context_limit: int,
    ) -> GraphContextSearchResponse:
        """Prune graph evidence using semantic and graph signals."""
        if context_limit < response.seed_count:
            raise ValueError("context_limit must be at least the number of vector seeds")

        if context_limit > response.context_limit:
            raise ValueError("context_limit cannot exceed the source graph-context limit")

        record_ids = [evidence.record_id for evidence in response.evidence]

        if len(record_ids) != len(set(record_ids)):
            raise ValueError("Graph-context response contains duplicate evidence records")

        seed_evidence = [evidence for evidence in response.evidence if _is_vector_seed(evidence)]

        if len(seed_evidence) != (response.seed_count):
            raise ValueError("Graph-context seed_count does not match vector-seed provenance")

        seed_evidence = sorted(
            seed_evidence,
            key=lambda evidence: (
                _vector_seed_rank(evidence),
                evidence.source_order,
                evidence.record_id,
            ),
        )

        graph_evidence = [
            evidence for evidence in response.evidence if not _is_vector_seed(evidence)
        ]

        query_embedding = self._query_embedding(response.query)

        scored_graph_evidence = [
            (
                evidence,
                *self._combined_score(
                    evidence,
                    query_embedding,
                ),
            )
            for evidence in graph_evidence
        ]

        scored_graph_evidence.sort(
            key=lambda item: (
                -item[1],
                -item[2],
                -item[3],
                _best_graph_seed_rank(item[0]),
                item[0].source_order,
                item[0].record_id,
            )
        )

        graph_budget = context_limit - len(seed_evidence)

        selected_graph_evidence = [item[0] for item in scored_graph_evidence[:graph_budget]]

        selected_evidence = seed_evidence + selected_graph_evidence

        return response.model_copy(
            update={
                "context_limit": (context_limit),
                "context_count": len(selected_evidence),
                "evidence": (selected_evidence),
            }
        )
