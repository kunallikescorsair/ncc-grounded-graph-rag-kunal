"""Evaluation of graph-added NCC retrieval context."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from ncc_grounded_graph_rag.schemas.retrieval import (
    GraphContextSearchResponse,
)

type GraphContextSearchFunction = Callable[
    [str],
    GraphContextSearchResponse,
]


class GoldenGraphContextQuery(BaseModel):
    """One manually verified graph-context benchmark query."""

    model_config = ConfigDict(frozen=True)

    query_id: str
    query: str

    primary_record_ids: list[str] = Field(min_length=1)

    support_record_ids: list[str] = Field(min_length=1)

    notes: str | None = None


class GraphContextGoldenSet(BaseModel):
    """Collection of graph-context benchmark queries."""

    model_config = ConfigDict(frozen=True)

    queries: list[GoldenGraphContextQuery] = Field(min_length=1)


class GraphContextQueryEvaluation(BaseModel):
    """Evaluation result for one graph-context query."""

    model_config = ConfigDict(frozen=True)

    query_id: str
    query: str

    primary_record_ids: list[str]
    support_record_ids: list[str]

    seed_record_ids: list[str]
    context_record_ids: list[str]

    primary_seed_recall: float = Field(
        ge=0.0,
        le=1.0,
    )

    primary_context_recall: float = Field(
        ge=0.0,
        le=1.0,
    )

    support_seed_recall: float = Field(
        ge=0.0,
        le=1.0,
    )

    support_context_recall: float = Field(
        ge=0.0,
        le=1.0,
    )

    support_recall_gain: float = Field(
        ge=-1.0,
        le=1.0,
    )

    graph_added_record_count: int = Field(ge=0)

    graph_added_support_count: int = Field(ge=0)

    graph_added_support_precision: float = Field(
        ge=0.0,
        le=1.0,
    )


class GraphContextMetrics(BaseModel):
    """Aggregate graph-context evaluation metrics."""

    model_config = ConfigDict(frozen=True)

    query_count: int = Field(ge=1)

    primary_seed_recall: float = Field(
        ge=0.0,
        le=1.0,
    )

    primary_context_recall: float = Field(
        ge=0.0,
        le=1.0,
    )

    support_seed_recall: float = Field(
        ge=0.0,
        le=1.0,
    )

    support_context_recall: float = Field(
        ge=0.0,
        le=1.0,
    )

    support_recall_gain: float = Field(
        ge=-1.0,
        le=1.0,
    )

    average_graph_added_records: float = Field(ge=0.0)

    graph_added_support_precision: float = Field(
        ge=0.0,
        le=1.0,
    )


class GraphContextEvaluationReport(BaseModel):
    """Complete evaluation of graph-expanded retrieval context."""

    model_config = ConfigDict(frozen=True)

    golden_set_path: str

    seed_k: int = Field(ge=1)
    context_limit: int = Field(ge=1)

    metrics: GraphContextMetrics

    queries: list[GraphContextQueryEvaluation]


def load_graph_context_golden_set(
    path: Path,
) -> GraphContextGoldenSet:
    """Load and validate graph-context golden queries."""
    if not path.is_file():
        raise FileNotFoundError(f"Graph-context golden set does not exist: {path}")

    raw_data = yaml.safe_load(path.read_text(encoding="utf-8"))

    if raw_data is None:
        raise ValueError("Graph-context golden set is empty")

    golden_set = GraphContextGoldenSet.model_validate(raw_data)

    query_ids = [query.query_id for query in golden_set.queries]

    if len(query_ids) != len(set(query_ids)):
        raise ValueError("Graph-context golden set contains duplicate query_id values")

    for query in golden_set.queries:
        primary_ids = query.primary_record_ids

        support_ids = query.support_record_ids

        if len(primary_ids) != len(set(primary_ids)):
            raise ValueError(f"Query {query.query_id!r} contains duplicate primary record IDs")

        if len(support_ids) != len(set(support_ids)):
            raise ValueError(f"Query {query.query_id!r} contains duplicate support record IDs")

        overlap = set(primary_ids) & set(support_ids)

        if overlap:
            raise ValueError(
                f"Query {query.query_id!r} contains "
                "records labelled as both primary "
                "and supporting evidence"
            )

    return golden_set


def _recall(
    relevant_record_ids: set[str],
    retrieved_record_ids: set[str],
) -> float:
    """Calculate set recall."""
    return len(relevant_record_ids & retrieved_record_ids) / len(relevant_record_ids)


def _seed_record_ids(
    response: GraphContextSearchResponse,
) -> list[str]:
    """Extract vector seed IDs from graph-context provenance."""
    return [
        evidence.record_id
        for evidence in response.evidence
        if any(origin.source == "vector_seed" for origin in evidence.origins)
    ]


def evaluate_graph_context(
    golden_set: GraphContextGoldenSet,
    search_function: GraphContextSearchFunction,
    golden_set_path: str,
) -> GraphContextEvaluationReport:
    """Measure supporting evidence added by graph expansion."""
    query_results: list[GraphContextQueryEvaluation] = []

    seed_k: int | None = None
    context_limit: int | None = None

    total_graph_added_records = 0
    total_graph_added_support = 0

    for golden_query in golden_set.queries:
        response = search_function(golden_query.query)

        if response.query != golden_query.query:
            raise ValueError("Graph-context retriever returned a mismatched query")

        if seed_k is None:
            seed_k = response.seed_k
            context_limit = response.context_limit
        elif response.seed_k != seed_k or response.context_limit != context_limit:
            raise ValueError("Graph-context configuration changed during evaluation")

        context_record_ids = [evidence.record_id for evidence in response.evidence]

        if len(context_record_ids) != len(set(context_record_ids)):
            raise ValueError("Graph-context response contains duplicate evidence records")

        if response.context_count != len(context_record_ids):
            raise ValueError("Graph-context response has an invalid context_count")

        seed_record_ids = _seed_record_ids(response)

        if len(seed_record_ids) != (response.seed_count):
            raise ValueError(
                "Graph-context response seed_count does not match vector-seed provenance"
            )

        primary_ids = set(golden_query.primary_record_ids)

        support_ids = set(golden_query.support_record_ids)

        seed_ids = set(seed_record_ids)

        context_ids = set(context_record_ids)

        graph_added_ids = context_ids - seed_ids

        graph_added_support_ids = graph_added_ids & support_ids

        primary_seed_recall = _recall(
            primary_ids,
            seed_ids,
        )

        primary_context_recall = _recall(
            primary_ids,
            context_ids,
        )

        support_seed_recall = _recall(
            support_ids,
            seed_ids,
        )

        support_context_recall = _recall(
            support_ids,
            context_ids,
        )

        support_recall_gain = support_context_recall - support_seed_recall

        graph_added_record_count = len(graph_added_ids)

        graph_added_support_count = len(graph_added_support_ids)

        if graph_added_record_count == 0:
            graph_added_support_precision = 0.0
        else:
            graph_added_support_precision = graph_added_support_count / graph_added_record_count

        total_graph_added_records += graph_added_record_count

        total_graph_added_support += graph_added_support_count

        query_results.append(
            GraphContextQueryEvaluation(
                query_id=(golden_query.query_id),
                query=golden_query.query,
                primary_record_ids=(golden_query.primary_record_ids),
                support_record_ids=(golden_query.support_record_ids),
                seed_record_ids=(seed_record_ids),
                context_record_ids=(context_record_ids),
                primary_seed_recall=(primary_seed_recall),
                primary_context_recall=(primary_context_recall),
                support_seed_recall=(support_seed_recall),
                support_context_recall=(support_context_recall),
                support_recall_gain=(support_recall_gain),
                graph_added_record_count=(graph_added_record_count),
                graph_added_support_count=(graph_added_support_count),
                graph_added_support_precision=(graph_added_support_precision),
            )
        )

    if seed_k is None or context_limit is None:
        raise ValueError("Graph-context evaluation produced no queries")

    query_count = len(query_results)

    if total_graph_added_records == 0:
        graph_added_support_precision = 0.0
    else:
        graph_added_support_precision = total_graph_added_support / total_graph_added_records

    metrics = GraphContextMetrics(
        query_count=query_count,
        primary_seed_recall=(
            sum(result.primary_seed_recall for result in query_results) / query_count
        ),
        primary_context_recall=(
            sum(result.primary_context_recall for result in query_results) / query_count
        ),
        support_seed_recall=(
            sum(result.support_seed_recall for result in query_results) / query_count
        ),
        support_context_recall=(
            sum(result.support_context_recall for result in query_results) / query_count
        ),
        support_recall_gain=(
            sum(result.support_recall_gain for result in query_results) / query_count
        ),
        average_graph_added_records=(total_graph_added_records / query_count),
        graph_added_support_precision=(graph_added_support_precision),
    )

    return GraphContextEvaluationReport(
        golden_set_path=golden_set_path,
        seed_k=seed_k,
        context_limit=context_limit,
        metrics=metrics,
        queries=query_results,
    )
