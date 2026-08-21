"""Evaluate evidence added by NCC graph-context expansion."""

from pathlib import Path

from ncc_grounded_graph_rag.evaluation.graph_context import (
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
from ncc_grounded_graph_rag.retrieval.scope import (
    select_answer_bearing_records,
)
from ncc_grounded_graph_rag.retrieval.vector import (
    SentenceTransformerBGEEncoder,
    VectorRetriever,
    load_vector_index,
)
from ncc_grounded_graph_rag.validation.record_integrity import (
    load_canonical_records,
)


def main() -> None:
    """Evaluate graph-added support over verified NCC queries."""
    project_root = Path(__file__).resolve().parents[1]

    canonical_records_path = project_root / "data" / "processed" / "canonical_records.jsonl"

    vector_index_path = project_root / "artifacts" / "indexes" / "ncc_bge_small_en_v1_5.npz"

    golden_set_path = project_root / "evaluation" / "golden" / "graph_context_queries.yaml"

    report_path = project_root / "artifacts" / "reports" / "graph_context_evaluation.json"

    all_records = load_canonical_records(canonical_records_path)

    retrieval_records = select_answer_bearing_records(all_records)

    golden_set = load_graph_context_golden_set(golden_set_path)

    retrieval_record_ids = {record.record_id for record in retrieval_records}

    golden_record_ids = {
        record_id
        for query in golden_set.queries
        for record_id in (query.primary_record_ids + query.support_record_ids)
    }

    unknown_record_ids = sorted(golden_record_ids - retrieval_record_ids)

    if unknown_record_ids:
        raise ValueError(
            "Graph-context golden set contains "
            "records outside the answer-bearing "
            "retrieval corpus: " + ", ".join(unknown_record_ids)
        )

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

    report = evaluate_graph_context(
        golden_set=golden_set,
        search_function=graph_retriever.search,
        golden_set_path=str(golden_set_path.resolve()),
    )

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path.write_text(
        report.model_dump_json(indent=2),
        encoding="utf-8",
    )

    metrics = report.metrics

    print(
        "Graph-context golden queries:",
        metrics.query_count,
    )

    print(
        "BGE seed k:",
        report.seed_k,
    )

    print(
        "Context limit:",
        report.context_limit,
    )

    print()

    print("Primary recall")

    print(
        "  BGE seeds:     ",
        f"{metrics.primary_seed_recall:.3f}",
    )

    print(
        "  Graph context: ",
        f"{metrics.primary_context_recall:.3f}",
    )

    print()

    print("Supporting-evidence recall")

    print(
        "  BGE seeds:     ",
        f"{metrics.support_seed_recall:.3f}",
    )

    print(
        "  Graph context: ",
        f"{metrics.support_context_recall:.3f}",
    )

    print(
        "  Graph gain:    ",
        f"{metrics.support_recall_gain:+.3f}",
    )

    print()

    print("Graph additions")

    print(
        "  Avg records/query:",
        f"{metrics.average_graph_added_records:.2f}",
    )

    print(
        "  Support precision:",
        f"{metrics.graph_added_support_precision:.3f}",
    )

    print()

    for query_result in report.queries:
        print(query_result.query_id)

        print(
            "  primary:",
            (
                f"seed="
                f"{query_result.primary_seed_recall:.3f}, "
                f"context="
                f"{query_result.primary_context_recall:.3f}"
            ),
        )

        print(
            "  support:",
            (
                f"seed="
                f"{query_result.support_seed_recall:.3f}, "
                f"context="
                f"{query_result.support_context_recall:.3f}, "
                f"gain="
                f"{query_result.support_recall_gain:+.3f}"
            ),
        )

        print(
            "  graph:",
            (
                f"{query_result.graph_added_support_count}/"
                f"{query_result.graph_added_record_count} "
                "added records are labelled support"
            ),
        )

        print()

    print(
        "Report saved to:",
        report_path,
    )


if __name__ == "__main__":
    main()
