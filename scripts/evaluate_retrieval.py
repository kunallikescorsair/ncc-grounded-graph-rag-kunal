"""Evaluate NCC lexical, vector and hybrid retrieval."""

from pathlib import Path

from ncc_grounded_graph_rag.evaluation.retrieval import (
    DEFAULT_RETRIEVAL_DEPTH,
    RetrievalEvaluationSuite,
    evaluate_retriever,
    load_golden_set,
)
from ncc_grounded_graph_rag.retrieval.hybrid import (
    HybridRetriever,
)
from ncc_grounded_graph_rag.retrieval.lexical import (
    BM25LexicalRetriever,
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
    """Evaluate all current retrieval baselines."""
    project_root = Path(__file__).resolve().parents[1]

    canonical_records_path = project_root / "data" / "processed" / "canonical_records.jsonl"

    vector_index_path = project_root / "artifacts" / "indexes" / "ncc_bge_small_en_v1_5.npz"

    golden_set_path = project_root / "evaluation" / "golden" / "retrieval_queries.yaml"

    report_path = project_root / "artifacts" / "reports" / "retrieval_evaluation.json"

    all_records = load_canonical_records(canonical_records_path)

    records = select_answer_bearing_records(all_records)

    golden_set = load_golden_set(golden_set_path)

    canonical_ids = {record.record_id for record in records}

    unknown_golden_ids = sorted(
        {
            record_id
            for query in golden_set.queries
            for record_id in (query.relevant_record_ids)
            if record_id not in canonical_ids
        }
    )

    if unknown_golden_ids:
        raise ValueError(
            "Golden set contains record IDs "
            "outside the retrieval corpus: " + ", ".join(unknown_golden_ids)
        )

    lexical_retriever = BM25LexicalRetriever(records)

    vector_index = load_vector_index(vector_index_path)

    encoder = SentenceTransformerBGEEncoder(
        model_name=vector_index.model_name,
        query_prefix=vector_index.query_prefix,
    )

    vector_retriever = VectorRetriever(
        records=records,
        index=vector_index,
        encoder=encoder,
    )

    hybrid_retriever = HybridRetriever(
        lexical_retriever=lexical_retriever,
        vector_retriever=vector_retriever,
        candidate_k=DEFAULT_RETRIEVAL_DEPTH,
    )

    def lexical_ranking(
        query: str,
        top_k: int,
    ) -> list[str]:
        response = lexical_retriever.search(
            query=query,
            top_k=top_k,
        )

        return [result.record_id for result in response.results]

    def vector_ranking(
        query: str,
        top_k: int,
    ) -> list[str]:
        response = vector_retriever.search(
            query=query,
            top_k=top_k,
        )

        return [result.record_id for result in response.results]

    def hybrid_ranking(
        query: str,
        top_k: int,
    ) -> list[str]:
        response = hybrid_retriever.search(
            query=query,
            top_k=top_k,
        )

        return [result.record_id for result in response.results]

    lexical_report = evaluate_retriever(
        retriever_name="BM25",
        golden_set=golden_set,
        ranking_function=lexical_ranking,
    )

    vector_report = evaluate_retriever(
        retriever_name="BGE Vector",
        golden_set=golden_set,
        ranking_function=vector_ranking,
    )

    hybrid_report = evaluate_retriever(
        retriever_name="Hybrid RRF",
        golden_set=golden_set,
        ranking_function=hybrid_ranking,
    )

    suite = RetrievalEvaluationSuite(
        golden_set_path=str(golden_set_path.resolve()),
        reports=[
            lexical_report,
            vector_report,
            hybrid_report,
        ],
    )

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path.write_text(
        suite.model_dump_json(indent=2),
        encoding="utf-8",
    )

    print(
        "Golden queries:",
        len(golden_set.queries),
    )

    print(
        "Retrieval corpus:",
        f"{len(records):,}",
    )

    print()

    print(f"{'Retriever':<16}{'R@1':>8}{'R@3':>8}{'R@5':>8}{'MRR':>8}")

    print("-" * 48)

    for report in suite.reports:
        metrics = report.metrics

        print(
            f"{report.retriever_name:<16}"
            f"{metrics.recall_at_1:>8.3f}"
            f"{metrics.recall_at_3:>8.3f}"
            f"{metrics.recall_at_5:>8.3f}"
            f"{metrics.mrr:>8.3f}"
        )

    print()

    for report in suite.reports:
        print(report.retriever_name)

        for query_result in report.queries:
            rank = (
                "-"
                if (query_result.first_relevant_rank is None)
                else str(query_result.first_relevant_rank)
            )

            print(
                " ",
                query_result.query_id,
                f"rank={rank}",
            )

        print()

    print(
        "Report saved to:",
        report_path,
    )


if __name__ == "__main__":
    main()
