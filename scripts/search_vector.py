"""Search canonical NCC evidence using vector similarity."""

import argparse
from pathlib import Path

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


def parse_args() -> argparse.Namespace:
    """Parse vector-search arguments."""
    parser = argparse.ArgumentParser(
        description=("Search NCC canonical evidence using vector similarity.")
    )

    parser.add_argument(
        "query",
        type=str,
        help="Search query.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Maximum number of results.",
    )

    parser.add_argument(
        "--device",
        default=None,
        help=("Optional torch device, for example 'cpu', 'mps' or 'cuda'."),
    )

    return parser.parse_args()


def make_snippet(
    text: str,
    max_length: int = 240,
) -> str:
    """Create a compact evidence preview."""
    normalized = " ".join(text.split())

    if len(normalized) <= max_length:
        return normalized

    return normalized[: max_length - 3].rstrip() + "..."


def main() -> None:
    """Run vector search against canonical NCC records."""
    args = parse_args()

    project_root = Path(__file__).resolve().parents[1]

    canonical_records_path = project_root / "data" / "processed" / "canonical_records.jsonl"

    index_path = project_root / "artifacts" / "indexes" / "ncc_bge_small_en_v1_5.npz"

    all_records = load_canonical_records(canonical_records_path)

    records = select_answer_bearing_records(all_records)

    index = load_vector_index(index_path)

    encoder = SentenceTransformerBGEEncoder(
        model_name=index.model_name,
        query_prefix=index.query_prefix,
        device=args.device,
    )

    retriever = VectorRetriever(
        records=records,
        index=index,
        encoder=encoder,
    )

    response = retriever.search(
        query=args.query,
        top_k=args.top_k,
    )

    print(
        "Model:",
        response.model_name,
    )

    print(
        "Indexed records:",
        f"{retriever.document_count:,}",
    )

    print(
        "Embedding dimension:",
        retriever.embedding_dimension,
    )

    print(
        "Results:",
        response.result_count,
    )

    for result in response.results:
        print(f"\n[{result.rank}] score={result.score:.4f}")

        print(
            "Type:",
            result.record_type.value,
        )

        print(
            "Record:",
            result.record_id,
        )

        print(
            "Citation:",
            result.citation,
        )

        snippet = make_snippet(result.text)

        if snippet:
            print(
                "Text:",
                snippet,
            )


if __name__ == "__main__":
    main()
