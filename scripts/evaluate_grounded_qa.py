"""Evaluate the complete local grounded NCC QA pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from ncc_grounded_graph_rag.evaluation.graph_context import (
    GraphContextGoldenSet,
    load_graph_context_golden_set,
)
from ncc_grounded_graph_rag.evaluation.grounded_qa import (
    GroundedQAEvaluationConfig,
    evaluate_grounded_qa,
)
from ncc_grounded_graph_rag.generation.context import (
    build_grounded_context,
)
from ncc_grounded_graph_rag.generation.ollama_model import (
    DEFAULT_OLLAMA_CONTEXT_LENGTH,
    DEFAULT_OLLAMA_MODEL,
    OllamaLanguageModel,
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
from ncc_grounded_graph_rag.schemas.answer import (
    GroundedContextPacket,
)
from ncc_grounded_graph_rag.validation.record_integrity import (
    load_canonical_records,
)

DEFAULT_EVALUATION_MAX_OUTPUT_TOKENS = 500


def parse_args() -> argparse.Namespace:
    """Parse evaluation command-line arguments."""
    parser = argparse.ArgumentParser(
        description=("Evaluate the complete local NCC Graph-RAG generation pipeline.")
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_OLLAMA_MODEL,
        help="Local Ollama model identifier.",
    )

    parser.add_argument(
        "--ollama-context-length",
        type=int,
        default=(DEFAULT_OLLAMA_CONTEXT_LENGTH),
    )

    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=(DEFAULT_EVALUATION_MAX_OUTPUT_TOKENS),
    )

    parser.add_argument(
        "--seed-k",
        type=int,
        default=DEFAULT_SEED_K,
    )

    parser.add_argument(
        "--context-limit",
        type=int,
        default=DEFAULT_CONTEXT_LIMIT,
    )

    parser.add_argument(
        "--query-limit",
        type=int,
        default=None,
        help=("Optionally evaluate only the first N golden questions."),
    )

    parser.add_argument(
        "--device",
        default=None,
        help=("Optional embedding device such as cpu, mps or cuda."),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=("Optional JSON report path."),
    )

    args = parser.parse_args()

    if args.query_limit is not None and args.query_limit < 1:
        parser.error("--query-limit must be greater than or equal to 1")

    return args


def _safe_model_name(
    model_name: str,
) -> str:
    """Convert a model identifier into a safe filename component."""
    return model_name.replace("/", "_").replace(":", "_").replace(" ", "_")


def main() -> None:
    """Run end-to-end grounded-QA evaluation."""
    args = parse_args()

    project_root = Path(__file__).resolve().parents[1]

    canonical_records_path = project_root / "data" / "processed" / "canonical_records.jsonl"

    vector_index_path = project_root / "artifacts" / "indexes" / "ncc_bge_small_en_v1_5.npz"

    golden_set_path = project_root / "evaluation" / "golden" / "graph_context_queries.yaml"

    golden_set = load_graph_context_golden_set(golden_set_path)

    if args.query_limit is not None:
        golden_set = GraphContextGoldenSet(queries=(golden_set.queries[: args.query_limit]))

    all_records = load_canonical_records(canonical_records_path)

    retrieval_records = select_answer_bearing_records(all_records)

    retrieval_record_ids = {record.record_id for record in retrieval_records}

    golden_record_ids = {
        record_id
        for query in golden_set.queries
        for record_id in (query.primary_record_ids + query.support_record_ids)
    }

    unknown_record_ids = sorted(golden_record_ids - retrieval_record_ids)

    if unknown_record_ids:
        raise ValueError(
            "Grounded-QA golden set contains "
            "records outside the answer-bearing "
            "retrieval corpus: " + ", ".join(unknown_record_ids)
        )

    graph, _ = build_ncc_graph(all_records)

    vector_index = load_vector_index(vector_index_path)

    encoder = SentenceTransformerBGEEncoder(
        model_name=vector_index.model_name,
        query_prefix=(vector_index.query_prefix),
        device=args.device,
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
        seed_k=args.seed_k,
        context_limit=args.context_limit,
    )

    model = OllamaLanguageModel(
        model_name=args.model,
        max_output_tokens=(args.max_output_tokens),
        context_length=(args.ollama_context_length),
    )

    configuration = GroundedQAEvaluationConfig(
        model_name=model.model_name,
        seed_k=args.seed_k,
        context_limit=(args.context_limit),
        max_output_tokens=(args.max_output_tokens),
        model_context_length=(args.ollama_context_length),
        temperature=model.temperature,
        seed=model.seed,
    )

    def context_function(
        query: str,
    ) -> GroundedContextPacket:
        response = graph_retriever.search(query)

        return build_grounded_context(response)

    report = evaluate_grounded_qa(
        golden_set=golden_set,
        context_function=context_function,
        model=model,
        configuration=configuration,
        golden_set_path=str(golden_set_path.resolve()),
    )

    if args.output is None:
        safe_model_name = _safe_model_name(model.model_name)

        report_path = (
            project_root
            / "artifacts"
            / "reports"
            / (f"grounded_qa_evaluation_{safe_model_name}.json")
        )
    else:
        report_path = args.output

        if not report_path.is_absolute():
            report_path = project_root / report_path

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
        "Grounded-QA golden queries:",
        metrics.query_count,
    )

    print(
        "Model:",
        report.configuration.model_name,
    )

    print(
        "BGE seed k:",
        report.configuration.seed_k,
    )

    print(
        "Context limit:",
        report.configuration.context_limit,
    )

    print(
        "Model context:",
        (report.configuration.model_context_length),
    )

    print()

    print("Policy outcomes")

    print(
        "  Accepted:",
        (f"{metrics.accepted_count}/{metrics.query_count} ({metrics.accepted_rate:.3f})"),
    )

    print(
        "  Abstained:",
        (f"{metrics.abstained_count}/{metrics.query_count} ({metrics.abstention_rate:.3f})"),
    )

    print(
        "  Blocked:",
        (f"{metrics.blocked_count}/{metrics.query_count} ({metrics.blocked_rate:.3f})"),
    )

    print()

    print("Citation structure")

    print(
        "  Validity rate:",
        (f"{metrics.citation_validity_rate:.3f}"),
    )

    print(
        "  Labelled citation precision:",
        (f"{metrics.labelled_citation_precision:.3f}"),
    )

    print(
        "  Valid citations:",
        metrics.valid_citation_count,
    )

    print(
        "  Labelled citations:",
        metrics.labelled_citation_count,
    )

    print()

    print("Retrieval coverage")

    print(
        "  Primary context recall:",
        (f"{metrics.average_primary_context_recall:.3f}"),
    )

    print(
        "  Support context recall:",
        (f"{metrics.average_support_context_recall:.3f}"),
    )

    print()

    print("Citation coverage")

    print(
        "  Primary citation recall:",
        (f"{metrics.average_primary_citation_recall:.3f}"),
    )

    print(
        "  Support citation recall:",
        (f"{metrics.average_support_citation_recall:.3f}"),
    )

    print()

    print("Latency")

    print(
        "  Avg retrieval:",
        (f"{metrics.average_retrieval_seconds:.3f}s"),
    )

    print(
        "  Avg generation:",
        (f"{metrics.average_generation_seconds:.3f}s"),
    )

    print(
        "  Avg total:",
        (f"{metrics.average_total_seconds:.3f}s"),
    )

    print()

    for result in report.queries:
        print(result.query_id)

        print(
            "  decision:",
            result.decision,
        )

        print(
            "  context recall:",
            (
                f"primary="
                f"{result.primary_context_recall:.3f}, "
                f"support="
                f"{result.support_context_recall:.3f}"
            ),
        )

        print(
            "  citation recall:",
            (
                f"primary="
                f"{result.primary_citation_recall:.3f}, "
                f"support="
                f"{result.support_citation_recall:.3f}"
            ),
        )

        print(
            "  labelled citation precision:",
            (f"{result.labelled_citation_precision:.3f}"),
        )

        print(
            "  cited evidence:",
            (", ".join(result.cited_evidence_ids) or "none"),
        )

        print(
            "  latency:",
            (f"{result.total_seconds:.3f}s"),
        )

        print()

    print(
        "Report saved to:",
        report_path,
    )


def make_configuration() -> GroundedQAEvaluationConfig:
    """Create deterministic benchmark configuration."""
    return GroundedQAEvaluationConfig(
        model_name="fake-model",
        seed_k=5,
        context_limit=20,
        max_output_tokens=500,
        model_context_length=8192,
        temperature=0.0,
        seed=42,
    )


if __name__ == "__main__":
    main()
