"""Deterministic reranking and pruning of graph-expanded NCC context."""

from __future__ import annotations

from ncc_grounded_graph_rag.schemas.retrieval import (
    GraphContextEvidence,
    GraphContextSearchResponse,
)

_SOURCE_WEIGHT = {
    "parent": 1.00,
    "child": 1.00,
    "reference": 0.95,
    "sibling": 0.80,
}


def _is_vector_seed(
    evidence: GraphContextEvidence,
) -> bool:
    """Return whether evidence originated directly from vector retrieval."""
    return any(origin.source == "vector_seed" for origin in evidence.origins)


def _vector_seed_rank(
    evidence: GraphContextEvidence,
) -> int:
    """Return the vector rank for seed evidence."""
    ranks = [origin.seed_rank for origin in evidence.origins if origin.source == "vector_seed"]

    if not ranks:
        raise ValueError("Evidence is not a vector seed")

    return min(ranks)


def graph_provenance_score(
    evidence: GraphContextEvidence,
) -> float:
    """Score graph-added evidence using deterministic provenance signals."""
    graph_origins = [origin for origin in evidence.origins if origin.source != "vector_seed"]

    if not graph_origins:
        return 0.0

    origin_scores: list[float] = []

    for origin in graph_origins:
        source_weight = _SOURCE_WEIGHT[origin.source]

        rank_weight = 1.0 / (1.0 + 0.20 * (origin.seed_rank - 1))

        distance_weight = 1.0 / (1.0 + 0.25 * origin.graph_distance)

        origin_scores.append(source_weight * rank_weight * distance_weight)

    best_origin_score = max(origin_scores)

    distinct_seed_count = len({origin.seed_record_id for origin in graph_origins})

    consensus_bonus = 0.12 * max(
        0,
        distinct_seed_count - 1,
    )

    multiple_origin_bonus = 0.03 * max(
        0,
        len(graph_origins) - 1,
    )

    return best_origin_score + consensus_bonus + multiple_origin_bonus


def _best_graph_seed_rank(
    evidence: GraphContextEvidence,
) -> int:
    """Return best seed rank among graph origins."""
    ranks = [origin.seed_rank for origin in evidence.origins if origin.source != "vector_seed"]

    if not ranks:
        return 10**9

    return min(ranks)


class GraphContextReranker:
    """Rerank graph-added evidence while preserving BGE seeds."""

    def rerank(
        self,
        response: GraphContextSearchResponse,
        context_limit: int,
    ) -> GraphContextSearchResponse:
        """Prune graph context to a smaller deterministic budget."""
        if context_limit < response.seed_count:
            raise ValueError("context_limit must be at least the number of vector seeds")

        if context_limit > response.context_limit:
            raise ValueError("context_limit cannot exceed the source graph-context limit")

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

        graph_evidence = sorted(
            graph_evidence,
            key=lambda evidence: (
                -graph_provenance_score(evidence),
                _best_graph_seed_rank(evidence),
                evidence.source_order,
                evidence.record_id,
            ),
        )

        graph_budget = context_limit - len(seed_evidence)

        selected_evidence = seed_evidence + graph_evidence[:graph_budget]

        return response.model_copy(
            update={
                "context_limit": (context_limit),
                "context_count": len(selected_evidence),
                "evidence": (selected_evidence),
            }
        )
