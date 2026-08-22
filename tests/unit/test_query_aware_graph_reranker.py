"""Tests for query-aware NCC graph-context reranking."""

import numpy as np
import pytest

from ncc_grounded_graph_rag.retrieval.query_aware_reranker import (
    QueryAwareGraphContextReranker,
)
from ncc_grounded_graph_rag.retrieval.vector import (
    FloatArray,
    VectorIndex,
)
from ncc_grounded_graph_rag.schemas.evidence import (
    EvidenceType,
)
from ncc_grounded_graph_rag.schemas.retrieval import (
    GraphContextEvidence,
    GraphContextOrigin,
    GraphContextSearchResponse,
)


class StubEncoder:
    """Deterministic query encoder for reranker tests."""

    @property
    def model_name(self) -> str:
        return "test-model"

    @property
    def query_prefix(self) -> str:
        return "test-prefix"

    def encode_documents(
        self,
        texts: list[str],
        batch_size: int = 32,
    ) -> FloatArray:
        del texts
        del batch_size

        raise NotImplementedError

    def encode_query(
        self,
        query: str,
    ) -> FloatArray:
        del query

        return np.asarray(
            [1.0, 0.0],
            dtype=np.float32,
        )


def origin(
    source: str,
    seed_record_id: str,
    seed_rank: int,
    graph_distance: int,
) -> GraphContextOrigin:
    """Create one evidence origin."""
    return GraphContextOrigin(
        source=source,  # type: ignore[arg-type]
        seed_record_id=seed_record_id,
        seed_rank=seed_rank,
        seed_score=0.9,
        graph_distance=graph_distance,
    )


def evidence(
    record_id: str,
    origins: list[GraphContextOrigin],
    source_order: int,
) -> GraphContextEvidence:
    """Create compact graph evidence."""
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


def make_index() -> VectorIndex:
    """Create normalized persisted-style vectors."""
    return VectorIndex(
        record_ids=(
            "seed-1",
            "seed-2",
            "semantic-support",
            "graph-only",
            "middle",
        ),
        embeddings=np.asarray(
            [
                [1.0, 0.0],
                [0.8, 0.6],
                [1.0, 0.0],
                [0.0, 1.0],
                [0.6, 0.8],
            ],
            dtype=np.float32,
        ),
        model_name="test-model",
        query_prefix="test-prefix",
    )


def make_response() -> GraphContextSearchResponse:
    """Create graph-expanded evidence for tests."""
    items = [
        evidence(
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
        evidence(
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
        evidence(
            "semantic-support",
            [
                origin(
                    "sibling",
                    "seed-2",
                    2,
                    2,
                )
            ],
            30,
        ),
        evidence(
            "graph-only",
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
        evidence(
            "middle",
            [
                origin(
                    "reference",
                    "seed-1",
                    1,
                    1,
                )
            ],
            20,
        ),
    ]

    return GraphContextSearchResponse(
        query="relevant query",
        seed_k=2,
        context_limit=5,
        seed_count=2,
        context_count=5,
        evidence=items,
    )


def test_vector_seeds_are_preserved() -> None:
    """Query-aware pruning must retain every BGE seed."""
    reranker = QueryAwareGraphContextReranker(
        index=make_index(),
        encoder=StubEncoder(),
    )

    response = reranker.rerank(
        make_response(),
        context_limit=2,
    )

    assert [item.record_id for item in response.evidence] == [
        "seed-1",
        "seed-2",
    ]


def test_semantic_relevance_can_beat_graph_proximity() -> None:
    """Highly relevant text should beat irrelevant close topology."""
    reranker = QueryAwareGraphContextReranker(
        index=make_index(),
        encoder=StubEncoder(),
    )

    response = reranker.rerank(
        make_response(),
        context_limit=3,
    )

    assert response.evidence[2].record_id == "semantic-support"


def test_reranking_is_deterministic() -> None:
    """Repeated reranking should return identical evidence."""
    reranker = QueryAwareGraphContextReranker(
        index=make_index(),
        encoder=StubEncoder(),
    )

    first = reranker.rerank(
        make_response(),
        context_limit=4,
    )

    second = reranker.rerank(
        make_response(),
        context_limit=4,
    )

    assert [item.record_id for item in first.evidence] == [
        item.record_id for item in second.evidence
    ]


def test_missing_index_record_is_rejected() -> None:
    """Every graph candidate must have a persisted embedding."""
    response = make_response()

    missing = evidence(
        "not-indexed",
        [
            origin(
                "sibling",
                "seed-1",
                1,
                2,
            )
        ],
        99,
    )

    response = response.model_copy(
        update={
            "context_count": 6,
            "context_limit": 6,
            "evidence": [
                *response.evidence,
                missing,
            ],
        }
    )

    reranker = QueryAwareGraphContextReranker(
        index=make_index(),
        encoder=StubEncoder(),
    )

    with pytest.raises(
        ValueError,
        match="missing from the persisted vector index",
    ):
        reranker.rerank(
            response,
            context_limit=6,
        )


def test_invalid_context_budget_is_rejected() -> None:
    """Budget must preserve seeds and stay within candidate pool."""
    reranker = QueryAwareGraphContextReranker(
        index=make_index(),
        encoder=StubEncoder(),
    )

    with pytest.raises(
        ValueError,
        match="number of vector seeds",
    ):
        reranker.rerank(
            make_response(),
            context_limit=1,
        )

    with pytest.raises(
        ValueError,
        match="cannot exceed",
    ):
        reranker.rerank(
            make_response(),
            context_limit=6,
        )


def test_encoder_and_index_must_match() -> None:
    """Query encoder must use the persisted index configuration."""

    class WrongEncoder(StubEncoder):
        @property
        def model_name(self) -> str:
            return "wrong-model"

    with pytest.raises(
        ValueError,
        match="model does not match",
    ):
        QueryAwareGraphContextReranker(
            index=make_index(),
            encoder=WrongEncoder(),
        )
