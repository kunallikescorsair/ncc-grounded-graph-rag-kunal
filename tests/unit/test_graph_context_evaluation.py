"""Tests for graph-context retrieval evaluation."""

from pathlib import Path

import pytest

from ncc_grounded_graph_rag.evaluation.graph_context import (
    GraphContextGoldenSet,
    evaluate_graph_context,
    load_graph_context_golden_set,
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
    source: str,
    seed_record_id: str,
    seed_rank: int,
    graph_distance: int,
) -> GraphContextEvidence:
    """Create compact graph-context evidence for tests."""
    return GraphContextEvidence(
        record_id=record_id,
        record_type=(EvidenceType.SUBCLAUSE),
        source_order=0,
        sptc=None,
        title=None,
        citation=record_id,
        text=record_id,
        origins=[
            GraphContextOrigin(
                source=source,  # type: ignore[arg-type]
                seed_record_id=(seed_record_id),
                seed_rank=seed_rank,
                seed_score=0.9,
                graph_distance=graph_distance,
            )
        ],
    )


def test_load_graph_context_golden_set(
    tmp_path: Path,
) -> None:
    """Valid graph-context YAML should load."""
    path = tmp_path / "graph_context.yaml"

    path.write_text(
        """
queries:
  - query_id: alpha
    query: "Find alpha"
    primary_record_ids:
      - "primary-a"
    support_record_ids:
      - "support-a"
""".strip(),
        encoding="utf-8",
    )

    golden_set = load_graph_context_golden_set(path)

    assert len(golden_set.queries) == 1

    assert golden_set.queries[0].query_id == "alpha"


def test_duplicate_query_ids_are_rejected(
    tmp_path: Path,
) -> None:
    """Graph-context query identifiers must be unique."""
    path = tmp_path / "graph_context.yaml"

    path.write_text(
        """
queries:
  - query_id: duplicate
    query: "First"
    primary_record_ids:
      - "primary-a"
    support_record_ids:
      - "support-a"

  - query_id: duplicate
    query: "Second"
    primary_record_ids:
      - "primary-b"
    support_record_ids:
      - "support-b"
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="duplicate query_id",
    ):
        load_graph_context_golden_set(path)


def test_primary_and_support_overlap_is_rejected(
    tmp_path: Path,
) -> None:
    """One record cannot be both primary and supporting evidence."""
    path = tmp_path / "graph_context.yaml"

    path.write_text(
        """
queries:
  - query_id: overlap
    query: "Find evidence"
    primary_record_ids:
      - "record-a"
    support_record_ids:
      - "record-a"
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="both primary and supporting",
    ):
        load_graph_context_golden_set(path)


def test_graph_context_metrics_capture_support_gain() -> None:
    """Graph expansion should increase labelled support recall."""
    golden_set = GraphContextGoldenSet.model_validate(
        {
            "queries": [
                {
                    "query_id": "alpha",
                    "query": "Find alpha",
                    "primary_record_ids": ["primary"],
                    "support_record_ids": [
                        "support-1",
                        "support-2",
                        "support-3",
                    ],
                }
            ]
        }
    )

    def search(
        query: str,
    ) -> GraphContextSearchResponse:
        return GraphContextSearchResponse(
            query=query,
            seed_k=3,
            context_limit=6,
            seed_count=3,
            context_count=6,
            evidence=[
                make_evidence(
                    "primary",
                    "vector_seed",
                    "primary",
                    1,
                    0,
                ),
                make_evidence(
                    "other-seed",
                    "vector_seed",
                    "other-seed",
                    2,
                    0,
                ),
                make_evidence(
                    "support-1",
                    "vector_seed",
                    "support-1",
                    3,
                    0,
                ),
                make_evidence(
                    "support-2",
                    "sibling",
                    "primary",
                    1,
                    2,
                ),
                make_evidence(
                    "noise",
                    "reference",
                    "primary",
                    1,
                    1,
                ),
                make_evidence(
                    "support-3",
                    "parent",
                    "support-1",
                    3,
                    1,
                ),
            ],
        )

    report = evaluate_graph_context(
        golden_set=golden_set,
        search_function=search,
        golden_set_path="test.yaml",
    )

    metrics = report.metrics

    assert metrics.primary_seed_recall == pytest.approx(1.0)

    assert metrics.primary_context_recall == pytest.approx(1.0)

    assert metrics.support_seed_recall == pytest.approx(1.0 / 3.0)

    assert metrics.support_context_recall == pytest.approx(1.0)

    assert metrics.support_recall_gain == pytest.approx(2.0 / 3.0)

    assert metrics.average_graph_added_records == pytest.approx(3.0)

    assert metrics.graph_added_support_precision == pytest.approx(2.0 / 3.0)


def test_no_graph_additions_have_zero_precision() -> None:
    """No expansion should produce zero graph-support precision."""
    golden_set = GraphContextGoldenSet.model_validate(
        {
            "queries": [
                {
                    "query_id": "alpha",
                    "query": "Find alpha",
                    "primary_record_ids": ["primary"],
                    "support_record_ids": ["support"],
                }
            ]
        }
    )

    def search(
        query: str,
    ) -> GraphContextSearchResponse:
        return GraphContextSearchResponse(
            query=query,
            seed_k=2,
            context_limit=2,
            seed_count=2,
            context_count=2,
            evidence=[
                make_evidence(
                    "primary",
                    "vector_seed",
                    "primary",
                    1,
                    0,
                ),
                make_evidence(
                    "support",
                    "vector_seed",
                    "support",
                    2,
                    0,
                ),
            ],
        )

    report = evaluate_graph_context(
        golden_set=golden_set,
        search_function=search,
        golden_set_path="test.yaml",
    )

    assert report.metrics.support_recall_gain == 0.0

    assert report.metrics.average_graph_added_records == 0.0

    assert report.metrics.graph_added_support_precision == 0.0


def test_invalid_seed_count_is_rejected() -> None:
    """Seed count must agree with provenance."""
    golden_set = GraphContextGoldenSet.model_validate(
        {
            "queries": [
                {
                    "query_id": "alpha",
                    "query": "Find alpha",
                    "primary_record_ids": ["primary"],
                    "support_record_ids": ["support"],
                }
            ]
        }
    )

    def search(
        query: str,
    ) -> GraphContextSearchResponse:
        return GraphContextSearchResponse(
            query=query,
            seed_k=5,
            context_limit=20,
            seed_count=2,
            context_count=1,
            evidence=[
                make_evidence(
                    "primary",
                    "vector_seed",
                    "primary",
                    1,
                    0,
                )
            ],
        )

    with pytest.raises(
        ValueError,
        match="seed_count",
    ):
        evaluate_graph_context(
            golden_set=golden_set,
            search_function=search,
            golden_set_path="test.yaml",
        )
