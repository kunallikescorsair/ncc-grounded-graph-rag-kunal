"""Build the persisted NCC vector retrieval index."""

import argparse
from pathlib import Path

from ncc_grounded_graph_rag.retrieval.scope import (
    select_answer_bearing_records,
)
from ncc_grounded_graph_rag.retrieval.vector import (
    DEFAULT_MODEL_NAME,
    SentenceTransformerBGEEncoder,
    build_vector_index,
    save_vector_index,
)
from ncc_grounded_graph_rag.schemas.retrieval import (
    VectorIndexSummary,
)
from ncc_grounded_graph_rag.validation.record_integrity import (
    load_canonical_records,
)


def parse_args() -> argparse.Namespace:
    """Parse vector-index build arguments."""
    parser = argparse.ArgumentParser(
        description=("Build normalized vector embeddings for canonical NCC evidence.")
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_NAME,
        help="SentenceTransformers model identifier.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Embedding batch size.",
    )

    parser.add_argument(
        "--device",
        default=None,
        help=("Optional torch device, for example 'cpu', 'mps' or 'cuda'."),
    )

    return parser.parse_args()


def main() -> None:
    """Build and persist the real NCC vector index."""
    args = parse_args()

    project_root = Path(__file__).resolve().parents[1]

    canonical_records_path = project_root / "data" / "processed" / "canonical_records.jsonl"

    index_path = project_root / "artifacts" / "indexes" / "ncc_bge_small_en_v1_5.npz"

    report_path = project_root / "artifacts" / "reports" / "vector_index_summary.json"

    all_records = load_canonical_records(canonical_records_path)

    records = select_answer_bearing_records(all_records)

    encoder = SentenceTransformerBGEEncoder(
        model_name=args.model,
        device=args.device,
    )

    index = build_vector_index(
        records=records,
        encoder=encoder,
        batch_size=args.batch_size,
    )

    save_vector_index(
        index=index,
        output_path=index_path,
    )

    summary = VectorIndexSummary(
        model_name=index.model_name,
        query_prefix=index.query_prefix,
        record_count=index.record_count,
        embedding_dimension=(index.embedding_dimension),
        index_path=str(index_path.resolve()),
    )

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path.write_text(
        summary.model_dump_json(indent=2),
        encoding="utf-8",
    )

    print(
        "Model:",
        summary.model_name,
    )

    print(
        "Canonical records:",
        f"{summary.record_count:,}",
    )

    print(
        "Embedding dimension:",
        summary.embedding_dimension,
    )

    print(
        "Query instruction:",
        summary.query_prefix,
    )

    print(
        "Index saved to:",
        index_path,
    )

    print(
        "Summary saved to:",
        report_path,
    )


if __name__ == "__main__":
    main()
