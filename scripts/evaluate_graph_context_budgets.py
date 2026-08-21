"""Evaluate graph-context quality across pruning budgets."""

from __future__ import annotations

import json
from pathlib import Path

from ncc_grounded_graph_rag.evaluation.graph_context import (
    GraphContextEvaluationReport,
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


def main() -> None:
    """Compare graph-context quality at several context budgets."""
    project_root = Path(__file__).resolve().parents[1]

    canonical_records_path = project_root / "data" / "processed" / "canonical_records.jsonl"

    vector_index_path = project_root / "artifacts" / "indexes" / "ncc_bge_small_en_v1_5.npz"

    golden_set_path = project_root / "evaluation" / "golden" / "graph_context_queries.yaml"

    report_path = project_root / "artifacts" / "reports" / "graph_context_budget_evaluation.json"

    all_records = load_canonical_records(canonical_records_path)

    retrieval_records = select_answer_bearing_records(all_records)

    graph, _ = build_ncc_graph(all_records)

    vector_index = load_vector_index(vector_index_path)

    encoder = SentenceTransformerBGEEncoder(
        model_name=vector_index.model_name,
        query_prefix=vector_index.query_prefix,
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

    reranker = GraphContextReranker()

    golden_set = load_graph_context_golden_set(golden_set_path)

    # Retrieve once per query so every budget is evaluated
    # against exactly the same Phase 4B candidate context.
    base_responses = {
        query.query: (graph_retriever.search(query.query)) for query in golden_set.queries
    }

    reports: list[GraphContextEvaluationReport] = []

    for budget in CONTEXT_BUDGETS:

        def search(
            query: str,
            *,
            current_budget: int = budget,
        ) -> GraphContextSearchResponse:
            return reranker.rerank(
                base_responses[query],
                context_limit=(current_budget),
            )

        reports.append(
            evaluate_graph_context(
                golden_set=golden_set,
                search_function=search,
                golden_set_path=str(golden_set_path.resolve()),
            )
        )

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path.write_text(
        json.dumps(
            {"budgets": [report.model_dump(mode="json") for report in reports]},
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

    print()

    print(f"{'Budget':>8}{'Primary':>10}{'Support':>10}{'Gain':>10}{'Added':>10}{'Precision':>12}")

    print("-" * 60)

    for report in reports:
        metrics = report.metrics

        print(
            f"{report.context_limit:>8}"
            f"{metrics.primary_context_recall:>10.3f}"
            f"{metrics.support_context_recall:>10.3f}"
            f"{metrics.support_recall_gain:>+10.3f}"
            f"{metrics.average_graph_added_records:>10.2f}"
            f"{metrics.graph_added_support_precision:>12.3f}"
        )

    print()

    for report in reports:
        print(f"Budget {report.context_limit}")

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
