"""Compare topology-only and query-aware graph-context pruning."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from ncc_grounded_graph_rag.evaluation.graph_context import (
    GraphContextEvaluationReport,
    GraphContextGoldenSet,
    evaluate_graph_context,
    load_graph_context_golden_set,
)
from ncc_grounded_graph_rag.graph.builder import (
    build_ncc_graph,
)
from ncc_grounded_graph_rag.retrieval.graph_context import (
    DEFAULT_CONTEXT_LIMIT,
    DEFAULT_SEED_K,
    GraphContextRetriever,
)
from ncc_grounded_graph_rag.retrieval.graph_reranker import (
    GraphContextReranker,
)
from ncc_grounded_graph_rag.retrieval.query_aware_reranker import (
    QueryAwareGraphContextReranker,
)
from ncc_grounded_graph_rag.retrieval.scope import (
    select_answer_bearing_records,
)
from ncc_grounded_graph_rag.retrieval.vector import (
    SentenceTransformerBGEEncoder,
    VectorRetriever,
    load_vector_index,
)
from ncc_grounded_graph_rag.schemas.retrieval import (
    GraphContextSearchResponse,
)
from ncc_grounded_graph_rag.validation.record_integrity import (
    load_canonical_records,
)

CONTEXT_BUDGETS = (
    20,
    15,
    12,
    10,
    8,
)


type RerankFunction = Callable[
    [
        GraphContextSearchResponse,
        int,
    ],
    GraphContextSearchResponse,
]


def _evaluate_budgets(
    golden_set: GraphContextGoldenSet,
    golden_set_path: Path,
    base_responses: dict[
        str,
        GraphContextSearchResponse,
    ],
    rerank_function: RerankFunction,
) -> list[GraphContextEvaluationReport]:
    """Evaluate one reranking strategy across context budgets."""
    reports: list[GraphContextEvaluationReport] = []

    for budget in CONTEXT_BUDGETS:

        def search(
            query: str,
            *,
            current_budget: int = budget,
        ) -> GraphContextSearchResponse:
            return rerank_function(
                base_responses[query],
                current_budget,
            )

        report = evaluate_graph_context(
            golden_set=golden_set,
            search_function=search,
            golden_set_path=str(golden_set_path.resolve()),
        )

        reports.append(report)

    return reports


def _print_reports(
    name: str,
    reports: list[GraphContextEvaluationReport],
) -> None:
    """Print compact budget metrics for one strategy."""
    for report in reports:
        metrics = report.metrics

        print(
            f"{name:<14}"
            f"{report.context_limit:>8}"
            f"{metrics.primary_context_recall:>10.3f}"
            f"{metrics.support_context_recall:>10.3f}"
            f"{metrics.support_recall_gain:>10.3f}"
            f"{metrics.average_graph_added_records:>10.2f}"
            f"{metrics.graph_added_support_precision:>12.3f}"
        )


def main() -> None:
    """Run query-aware graph-context budget evaluation."""
    project_root = Path(__file__).resolve().parents[1]

    canonical_records_path = project_root / "data" / "processed" / "canonical_records.jsonl"

    vector_index_path = project_root / "artifacts" / "indexes" / "ncc_bge_small_en_v1_5.npz"

    golden_set_path = project_root / "evaluation" / "golden" / "graph_context_queries.yaml"

    report_path = (
        project_root / "artifacts" / "reports" / "query_aware_graph_context_evaluation.json"
    )

    all_records = load_canonical_records(canonical_records_path)

    retrieval_records = select_answer_bearing_records(all_records)

    graph, _ = build_ncc_graph(all_records)

    vector_index = load_vector_index(vector_index_path)

    encoder = SentenceTransformerBGEEncoder(
        model_name=(vector_index.model_name),
        query_prefix=(vector_index.query_prefix),
    )

    vector_retriever = VectorRetriever(
        records=retrieval_records,
        index=vector_index,
        encoder=encoder,
    )

    graph_retriever = GraphContextRetriever(
        records=all_records,
        graph=graph,
        vector_retriever=vector_retriever,
        seed_k=DEFAULT_SEED_K,
        context_limit=DEFAULT_CONTEXT_LIMIT,
    )

    topology_reranker = GraphContextReranker()

    query_aware_reranker = QueryAwareGraphContextReranker(
        index=vector_index,
        encoder=encoder,
    )

    golden_set = load_graph_context_golden_set(golden_set_path)

    base_responses = {
        query.query: (graph_retriever.search(query.query)) for query in golden_set.queries
    }

    topology_reports = _evaluate_budgets(
        golden_set=golden_set,
        golden_set_path=(golden_set_path),
        base_responses=(base_responses),
        rerank_function=(topology_reranker.rerank),
    )

    query_aware_reports = _evaluate_budgets(
        golden_set=golden_set,
        golden_set_path=(golden_set_path),
        base_responses=(base_responses),
        rerank_function=(query_aware_reranker.rerank),
    )

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path.write_text(
        json.dumps(
            {
                "semantic_weight": (query_aware_reranker.semantic_weight),
                "graph_weight": (query_aware_reranker.graph_weight),
                "context_budgets": (list(CONTEXT_BUDGETS)),
                "topology_only": [report.model_dump(mode="json") for report in topology_reports],
                "query_aware": [report.model_dump(mode="json") for report in query_aware_reports],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "Graph-context golden queries:",
        len(golden_set.queries),
    )

    print(
        "BGE seed k:",
        DEFAULT_SEED_K,
    )

    print(
        "Query-aware weights:",
        (
            f"semantic="
            f"{query_aware_reranker.semantic_weight:.2f}, "
            f"graph="
            f"{query_aware_reranker.graph_weight:.2f}"
        ),
    )

    print()

    print(
        f"{'Method':<14}"
        f"{'Budget':>8}"
        f"{'Primary':>10}"
        f"{'Support':>10}"
        f"{'Gain':>10}"
        f"{'Added':>10}"
        f"{'Precision':>12}"
    )

    print("-" * 74)

    _print_reports(
        "Topology",
        topology_reports,
    )

    _print_reports(
        "QueryAware",
        query_aware_reports,
    )

    print()

    for report in query_aware_reports:
        print(f"Query-aware budget {report.context_limit}")

        for result in report.queries:
            print(
                " ",
                result.query_id,
                (f"support={result.support_context_recall:.3f}"),
                (f"graph={result.graph_added_support_count}/{result.graph_added_record_count}"),
            )

        print()

    print(
        "Report saved to:",
        report_path,
    )


if __name__ == "__main__":
    main()
