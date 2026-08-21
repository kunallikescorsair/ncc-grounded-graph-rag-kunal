"""Tests for deterministic graph-context reranking."""

import pytest

from ncc_grounded_graph_rag.retrieval.graph_reranker import (
    GraphContextReranker,
)
from ncc_grounded_graph_rag.schemas.evidence import (
    EvidenceType,
)
from ncc_grounded_graph_rag.schemas.retrieval import (
    GraphContextEvidence,
    GraphContextOrigin,
    GraphContextSearchResponse,
)


def make_evidence(
    record_id: str,
    origins: list[GraphContextOrigin],
    source_order: int,
) -> GraphContextEvidence:
    """Create graph-context evidence for reranker tests."""
    return GraphContextEvidence(
        record_id=record_id,
        record_type=EvidenceType.SUBCLAUSE,
        source_order=source_order,
        sptc=None,
        title=None,
        citation=record_id,
        text=record_id,
        origins=origins,
    )


def origin(
    source: str,
    seed_record_id: str,
    seed_rank: int,
    graph_distance: int,
) -> GraphContextOrigin:
    """Create provenance for tests."""
    return GraphContextOrigin(
        source=source,  # type: ignore[arg-type]
        seed_record_id=seed_record_id,
        seed_rank=seed_rank,
        seed_score=0.9,
        graph_distance=graph_distance,
    )


def make_response() -> GraphContextSearchResponse:
    """Create reusable graph-context response."""
    evidence = [
        make_evidence(
            "seed-1",
            [
                origin(
                    "vector_seed",
                    "seed-1",
                    1,
                    0,
                )
            ],
            1,
        ),
        make_evidence(
            "seed-2",
            [
                origin(
                    "vector_seed",
                    "seed-2",
                    2,
                    0,
                )
            ],
            2,
        ),
        make_evidence(
            "parent-1",
            [
                origin(
                    "parent",
                    "seed-1",
                    1,
                    1,
                )
            ],
            10,
        ),
        make_evidence(
            "sibling-1",
            [
                origin(
                    "sibling",
                    "seed-1",
                    1,
                    2,
                )
            ],
            11,
        ),
        make_evidence(
            "consensus-reference",
            [
                origin(
                    "reference",
                    "seed-1",
                    1,
                    1,
                ),
                origin(
                    "reference",
                    "seed-2",
                    2,
                    1,
                ),
            ],
            12,
        ),
        make_evidence(
            "parent-2",
            [
                origin(
                    "parent",
                    "seed-2",
                    2,
                    1,
                )
            ],
            13,
        ),
    ]

    return GraphContextSearchResponse(
        query="test query",
        seed_k=2,
        context_limit=6,
        seed_count=2,
        context_count=6,
        evidence=evidence,
    )


def test_vector_seeds_are_always_preserved() -> None:
    """Reranking must never remove BGE seeds."""
    response = make_response()

    reranked = GraphContextReranker().rerank(
        response,
        context_limit=2,
    )

    assert [evidence.record_id for evidence in reranked.evidence] == [
        "seed-1",
        "seed-2",
    ]


def test_vector_seeds_remain_in_rank_order() -> None:
    """Seed ordering should continue to follow vector rank."""
    response = make_response()

    reversed_response = response.model_copy(update={"evidence": list(reversed(response.evidence))})

    reranked = GraphContextReranker().rerank(
        reversed_response,
        context_limit=4,
    )

    assert reranked.evidence[0].record_id == "seed-1"

    assert reranked.evidence[1].record_id == "seed-2"


def test_multi_seed_consensus_is_rewarded() -> None:
    """Evidence supported by multiple seeds should rank strongly."""
    response = make_response()

    reranked = GraphContextReranker().rerank(
        response,
        context_limit=3,
    )

    assert reranked.evidence[2].record_id == "consensus-reference"


def test_parent_beats_sibling_from_same_seed() -> None:
    """Closer direct hierarchy evidence should outrank a sibling."""
    response = make_response()

    reranked = GraphContextReranker().rerank(
        response,
        context_limit=6,
    )

    ids = [evidence.record_id for evidence in reranked.evidence]

    assert ids.index("parent-1") < ids.index("sibling-1")


def test_invalid_context_budgets_are_rejected() -> None:
    """Reranking must stay within valid pruning bounds."""
    response = make_response()

    reranker = GraphContextReranker()

    with pytest.raises(
        ValueError,
        match="number of vector seeds",
    ):
        reranker.rerank(
            response,
            context_limit=1,
        )

    with pytest.raises(
        ValueError,
        match="cannot exceed",
    ):
        reranker.rerank(
            response,
            context_limit=7,
        )
