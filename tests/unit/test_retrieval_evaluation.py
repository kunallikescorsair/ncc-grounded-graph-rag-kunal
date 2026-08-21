"""Tests for retrieval benchmark evaluation."""

from pathlib import Path

import pytest

from ncc_grounded_graph_rag.evaluation.retrieval import (
    RetrievalGoldenSet,
    evaluate_retriever,
    load_golden_set,
)


def test_load_golden_set(
    tmp_path: Path,
) -> None:
    """A valid YAML golden set should load correctly."""
    path = tmp_path / "retrieval_queries.yaml"

    path.write_text(
        """
queries:
  - query_id: alpha
    query: "Find alpha"
    relevant_record_ids:
      - "record-a"

  - query_id: beta
    query: "Find beta"
    relevant_record_ids:
      - "record-b"
""".strip(),
        encoding="utf-8",
    )

    golden_set = load_golden_set(path)

    assert len(golden_set.queries) == 2

    assert golden_set.queries[0].query_id == "alpha"


def test_duplicate_query_ids_are_rejected(
    tmp_path: Path,
) -> None:
    """Golden query identifiers must be unique."""
    path = tmp_path / "retrieval_queries.yaml"

    path.write_text(
        """
queries:
  - query_id: duplicate
    query: "First"
    relevant_record_ids:
      - "record-a"

  - query_id: duplicate
    query: "Second"
    relevant_record_ids:
      - "record-b"
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="duplicate query_id",
    ):
        load_golden_set(path)


def test_duplicate_relevant_ids_are_rejected(
    tmp_path: Path,
) -> None:
    """One query must not duplicate the same relevant record."""
    path = tmp_path / "retrieval_queries.yaml"

    path.write_text(
        """
queries:
  - query_id: alpha
    query: "Find alpha"
    relevant_record_ids:
      - "record-a"
      - "record-a"
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="duplicate relevant record IDs",
    ):
        load_golden_set(path)


def test_metrics_are_calculated_correctly() -> None:
    """Recall and MRR should reflect ranked relevance."""
    golden_set = RetrievalGoldenSet.model_validate(
        {
            "queries": [
                {
                    "query_id": "alpha",
                    "query": "Find alpha",
                    "relevant_record_ids": ["record-a"],
                },
                {
                    "query_id": "beta",
                    "query": "Find beta",
                    "relevant_record_ids": ["record-b"],
                },
            ]
        }
    )

    rankings = {
        "Find alpha": [
            "record-a",
            "other-1",
            "other-2",
        ],
        "Find beta": [
            "other-3",
            "other-4",
            "record-b",
        ],
    }

    def ranking_function(
        query: str,
        top_k: int,
    ) -> list[str]:
        return rankings[query][:top_k]

    report = evaluate_retriever(
        retriever_name="test",
        golden_set=golden_set,
        ranking_function=ranking_function,
    )

    assert report.metrics.recall_at_1 == pytest.approx(0.5)

    assert report.metrics.recall_at_3 == pytest.approx(1.0)

    assert report.metrics.recall_at_5 == pytest.approx(1.0)

    assert report.metrics.mrr == pytest.approx((1.0 + 1.0 / 3.0) / 2.0)


def test_multiple_relevant_records_use_true_recall() -> None:
    """Recall should account for every relevant record."""
    golden_set = RetrievalGoldenSet.model_validate(
        {
            "queries": [
                {
                    "query_id": "multiple",
                    "query": "Find provisions",
                    "relevant_record_ids": [
                        "record-a",
                        "record-b",
                    ],
                }
            ]
        }
    )

    def ranking_function(
        query: str,
        top_k: int,
    ) -> list[str]:
        _ = query

        return [
            "record-a",
            "other",
        ][:top_k]

    report = evaluate_retriever(
        retriever_name="test",
        golden_set=golden_set,
        ranking_function=ranking_function,
    )

    assert report.metrics.recall_at_1 == pytest.approx(0.5)

    assert report.metrics.recall_at_5 == pytest.approx(0.5)

    assert report.metrics.mrr == pytest.approx(1.0)


def test_missing_relevant_result_scores_zero() -> None:
    """A completely missed answer should contribute zero."""
    golden_set = RetrievalGoldenSet.model_validate(
        {
            "queries": [
                {
                    "query_id": "missing",
                    "query": "Missing answer",
                    "relevant_record_ids": ["record-a"],
                }
            ]
        }
    )

    def ranking_function(
        query: str,
        top_k: int,
    ) -> list[str]:
        _ = query

        return [
            "other-a",
            "other-b",
        ][:top_k]

    report = evaluate_retriever(
        retriever_name="test",
        golden_set=golden_set,
        ranking_function=ranking_function,
    )

    assert report.metrics.recall_at_1 == 0.0

    assert report.metrics.recall_at_3 == 0.0

    assert report.metrics.recall_at_5 == 0.0

    assert report.metrics.mrr == 0.0

    assert report.queries[0].first_relevant_rank is None


def test_invalid_rankings_are_rejected() -> None:
    """Evaluation should reject invalid retrieval output."""
    golden_set = RetrievalGoldenSet.model_validate(
        {
            "queries": [
                {
                    "query_id": "alpha",
                    "query": "Find alpha",
                    "relevant_record_ids": ["record-a"],
                }
            ]
        }
    )

    def duplicate_ranking(
        query: str,
        top_k: int,
    ) -> list[str]:
        _ = query
        _ = top_k

        return [
            "record-a",
            "record-a",
        ]

    with pytest.raises(
        ValueError,
        match="duplicate record IDs",
    ):
        evaluate_retriever(
            retriever_name="test",
            golden_set=golden_set,
            ranking_function=duplicate_ranking,
        )

    def valid_ranking(
        query: str,
        top_k: int,
    ) -> list[str]:
        _ = query
        _ = top_k

        return ["record-a"]

    with pytest.raises(
        ValueError,
        match="retrieval_depth",
    ):
        evaluate_retriever(
            retriever_name="test",
            golden_set=golden_set,
            ranking_function=valid_ranking,
            retrieval_depth=3,
        )
