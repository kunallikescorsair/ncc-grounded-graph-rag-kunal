"""Tests for deterministic grounded evidence packaging."""

import pytest

from ncc_grounded_graph_rag.generation.context import (
    build_grounded_context,
)
from ncc_grounded_graph_rag.schemas.evidence import (
    EvidenceType,
)
from ncc_grounded_graph_rag.schemas.retrieval import (
    GraphContextEvidence,
    GraphContextOrigin,
    GraphContextSearchResponse,
    GraphContextSource,
)


def make_evidence(
    record_id: str,
    source_order: int,
    source: GraphContextSource,
) -> GraphContextEvidence:
    """Create graph evidence for context tests."""
    return GraphContextEvidence(
        record_id=record_id,
        record_type=EvidenceType.SUBCLAUSE,
        source_order=source_order,
        sptc="A1G1",
        title="Test provision",
        citation=(f"NCC 2025 > {record_id}"),
        text=f"Text for {record_id}.",
        origins=[
            GraphContextOrigin(
                source=source,
                seed_record_id="seed-1",
                seed_rank=1,
                seed_score=0.9,
                graph_distance=(0 if source == "vector_seed" else 1),
            )
        ],
    )


def make_response(
    evidence: list[GraphContextEvidence],
) -> GraphContextSearchResponse:
    """Create graph-context response for tests."""
    return GraphContextSearchResponse(
        query="What is required?",
        seed_k=2,
        context_limit=max(
            2,
            len(evidence),
        ),
        seed_count=sum(
            1 for item in evidence if any(origin.source == "vector_seed" for origin in item.origins)
        ),
        context_count=len(evidence),
        evidence=evidence,
    )


def test_evidence_ids_are_stable_and_ordered() -> None:
    """Retrieved ordering should map directly to E1, E2, ..."""
    response = make_response(
        [
            make_evidence(
                "record-a",
                1,
                "vector_seed",
            ),
            make_evidence(
                "record-b",
                2,
                "parent",
            ),
        ]
    )

    context = build_grounded_context(response)

    assert [item.evidence_id for item in context.evidence] == [
        "E1",
        "E2",
    ]

    assert [item.record_id for item in context.evidence] == [
        "record-a",
        "record-b",
    ]


def test_canonical_metadata_is_preserved() -> None:
    """Grounded evidence must retain citation and provenance."""
    response = make_response(
        [
            make_evidence(
                "record-a",
                4,
                "reference",
            )
        ]
    )

    context = build_grounded_context(response)

    item = context.evidence[0]

    assert item.record_id == "record-a"

    assert item.citation == "NCC 2025 > record-a"

    assert item.sptc == "A1G1"

    assert item.origins[0].source == "reference"


def test_duplicate_records_are_rejected() -> None:
    """The generation packet must not contain duplicate records."""
    duplicate = make_evidence(
        "record-a",
        1,
        "vector_seed",
    )

    response = make_response(
        [
            duplicate,
            duplicate,
        ]
    )

    with pytest.raises(
        ValueError,
        match="duplicate evidence",
    ):
        build_grounded_context(response)


def test_invalid_context_count_is_rejected() -> None:
    """Retrieval metadata must agree with actual evidence."""
    response = make_response(
        [
            make_evidence(
                "record-a",
                1,
                "vector_seed",
            )
        ]
    )

    response = response.model_copy(update={"context_count": 2})

    with pytest.raises(
        ValueError,
        match="context_count",
    ):
        build_grounded_context(response)


def test_empty_evidence_is_supported_for_abstention() -> None:
    """No retrieved evidence should still form a valid packet."""
    response = GraphContextSearchResponse(
        query="Unknown NCC question",
        seed_k=5,
        context_limit=20,
        seed_count=0,
        context_count=0,
        evidence=[],
    )

    context = build_grounded_context(response)

    assert context.evidence_count == 0
    assert context.evidence == []
