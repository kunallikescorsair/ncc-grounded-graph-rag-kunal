"""Retrieval evaluation for canonical NCC evidence."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

DEFAULT_RETRIEVAL_DEPTH = 50

type RankingFunction = Callable[
    [str, int],
    Sequence[str],
]


class GoldenRetrievalQuery(BaseModel):
    """One manually verified retrieval benchmark query."""

    model_config = ConfigDict(frozen=True)

    query_id: str
    query: str

    relevant_record_ids: list[str] = Field(min_length=1)

    notes: str | None = None


class RetrievalGoldenSet(BaseModel):
    """Collection of manually verified retrieval queries."""

    model_config = ConfigDict(frozen=True)

    queries: list[GoldenRetrievalQuery] = Field(min_length=1)


class RetrievalQueryEvaluation(BaseModel):
    """Evaluation result for one golden query."""

    model_config = ConfigDict(frozen=True)

    query_id: str
    query: str

    relevant_record_ids: list[str]
    retrieved_record_ids: list[str]

    first_relevant_rank: int | None = Field(
        default=None,
        ge=1,
    )

    recall_at_1: float = Field(
        ge=0.0,
        le=1.0,
    )

    recall_at_3: float = Field(
        ge=0.0,
        le=1.0,
    )

    recall_at_5: float = Field(
        ge=0.0,
        le=1.0,
    )

    reciprocal_rank: float = Field(
        ge=0.0,
        le=1.0,
    )


class RetrievalMetrics(BaseModel):
    """Aggregate retrieval quality metrics."""

    model_config = ConfigDict(frozen=True)

    query_count: int = Field(ge=1)

    recall_at_1: float = Field(
        ge=0.0,
        le=1.0,
    )

    recall_at_3: float = Field(
        ge=0.0,
        le=1.0,
    )

    recall_at_5: float = Field(
        ge=0.0,
        le=1.0,
    )

    mrr: float = Field(
        ge=0.0,
        le=1.0,
    )


class RetrievalEvaluationReport(BaseModel):
    """Evaluation report for one retrieval strategy."""

    model_config = ConfigDict(frozen=True)

    retriever_name: str
    retrieval_depth: int = Field(ge=5)

    metrics: RetrievalMetrics

    queries: list[RetrievalQueryEvaluation]


class RetrievalEvaluationSuite(BaseModel):
    """Combined comparison of multiple retrieval strategies."""

    model_config = ConfigDict(frozen=True)

    golden_set_path: str

    reports: list[RetrievalEvaluationReport]


def load_golden_set(
    path: Path,
) -> RetrievalGoldenSet:
    """Load and validate a retrieval golden set from YAML."""
    if not path.is_file():
        raise FileNotFoundError(f"Golden retrieval set does not exist: {path}")

    raw_data = yaml.safe_load(path.read_text(encoding="utf-8"))

    if raw_data is None:
        raise ValueError("Golden retrieval set is empty")

    golden_set = RetrievalGoldenSet.model_validate(raw_data)

    query_ids = [query.query_id for query in golden_set.queries]

    if len(query_ids) != len(set(query_ids)):
        raise ValueError("Golden retrieval set contains duplicate query_id values")

    for query in golden_set.queries:
        relevant_ids = query.relevant_record_ids

        if len(relevant_ids) != len(set(relevant_ids)):
            raise ValueError(
                f"Golden retrieval query {query.query_id!r} contains duplicate relevant record IDs"
            )

    return golden_set


def _recall_at_k(
    relevant_record_ids: set[str],
    retrieved_record_ids: list[str],
    k: int,
) -> float:
    """Calculate recall among the first k retrieved records."""
    retrieved_at_k = set(retrieved_record_ids[:k])

    matches = relevant_record_ids & retrieved_at_k

    return len(matches) / len(relevant_record_ids)


def _first_relevant_rank(
    relevant_record_ids: set[str],
    retrieved_record_ids: list[str],
) -> int | None:
    """Return the first rank containing relevant evidence."""
    for rank, record_id in enumerate(
        retrieved_record_ids,
        start=1,
    ):
        if record_id in relevant_record_ids:
            return rank

    return None


def evaluate_retriever(
    retriever_name: str,
    golden_set: RetrievalGoldenSet,
    ranking_function: RankingFunction,
    retrieval_depth: int = DEFAULT_RETRIEVAL_DEPTH,
) -> RetrievalEvaluationReport:
    """Evaluate one retrieval strategy against a golden set."""
    if retrieval_depth < 5:
        raise ValueError("retrieval_depth must be at least 5")

    query_results: list[RetrievalQueryEvaluation] = []

    for golden_query in golden_set.queries:
        retrieved_record_ids = list(
            ranking_function(
                golden_query.query,
                retrieval_depth,
            )
        )

        if len(retrieved_record_ids) > retrieval_depth:
            raise ValueError("Ranking function returned more results than requested")

        if len(retrieved_record_ids) != len(set(retrieved_record_ids)):
            raise ValueError("Ranking function returned duplicate record IDs")

        relevant_record_ids = set(golden_query.relevant_record_ids)

        first_rank = _first_relevant_rank(
            relevant_record_ids,
            retrieved_record_ids,
        )

        reciprocal_rank = 0.0 if first_rank is None else 1.0 / first_rank

        query_results.append(
            RetrievalQueryEvaluation(
                query_id=(golden_query.query_id),
                query=golden_query.query,
                relevant_record_ids=(golden_query.relevant_record_ids),
                retrieved_record_ids=(retrieved_record_ids),
                first_relevant_rank=(first_rank),
                recall_at_1=(
                    _recall_at_k(
                        relevant_record_ids,
                        retrieved_record_ids,
                        1,
                    )
                ),
                recall_at_3=(
                    _recall_at_k(
                        relevant_record_ids,
                        retrieved_record_ids,
                        3,
                    )
                ),
                recall_at_5=(
                    _recall_at_k(
                        relevant_record_ids,
                        retrieved_record_ids,
                        5,
                    )
                ),
                reciprocal_rank=(reciprocal_rank),
            )
        )

    query_count = len(query_results)

    metrics = RetrievalMetrics(
        query_count=query_count,
        recall_at_1=(sum(result.recall_at_1 for result in query_results) / query_count),
        recall_at_3=(sum(result.recall_at_3 for result in query_results) / query_count),
        recall_at_5=(sum(result.recall_at_5 for result in query_results) / query_count),
        mrr=(sum(result.reciprocal_rank for result in query_results) / query_count),
    )

    return RetrievalEvaluationReport(
        retriever_name=retriever_name,
        retrieval_depth=retrieval_depth,
        metrics=metrics,
        queries=query_results,
    )
