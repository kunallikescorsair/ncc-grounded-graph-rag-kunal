"""Search canonical NCC evidence using hybrid RRF retrieval."""

import argparse
from pathlib import Path

from ncc_grounded_graph_rag.retrieval.hybrid import (
    DEFAULT_CANDIDATE_K,
    DEFAULT_RRF_K,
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


def parse_args() -> argparse.Namespace:
    """Parse hybrid-search arguments."""
    parser = argparse.ArgumentParser(
        description=("Search NCC canonical evidence using BM25 + vector Reciprocal Rank Fusion.")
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
        help="Maximum number of final hybrid results.",
    )

    parser.add_argument(
        "--candidate-k",
        type=int,
        default=DEFAULT_CANDIDATE_K,
        help=("Candidates requested independently from BM25 and vector retrieval."),
    )

    parser.add_argument(
        "--rrf-k",
        type=int,
        default=DEFAULT_RRF_K,
        help="Reciprocal Rank Fusion constant.",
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


def format_rank(
    rank: int | None,
) -> str:
    """Format an optional component rank."""
    if rank is None:
        return "-"

    return str(rank)


def format_score(
    score: float | None,
) -> str:
    """Format an optional component score."""
    if score is None:
        return "-"

    return f"{score:.4f}"


def main() -> None:
    """Run hybrid search against canonical NCC evidence."""
    args = parse_args()

    project_root = Path(__file__).resolve().parents[1]

    canonical_records_path = project_root / "data" / "processed" / "canonical_records.jsonl"

    index_path = project_root / "artifacts" / "indexes" / "ncc_bge_small_en_v1_5.npz"

    all_records = load_canonical_records(canonical_records_path)

    records = select_answer_bearing_records(all_records)

    lexical_retriever = BM25LexicalRetriever(records)

    vector_index = load_vector_index(index_path)

    encoder = SentenceTransformerBGEEncoder(
        model_name=vector_index.model_name,
        query_prefix=vector_index.query_prefix,
        device=args.device,
    )

    vector_retriever = VectorRetriever(
        records=records,
        index=vector_index,
        encoder=encoder,
    )

    hybrid_retriever = HybridRetriever(
        lexical_retriever=lexical_retriever,
        vector_retriever=vector_retriever,
        rrf_k=args.rrf_k,
        candidate_k=args.candidate_k,
    )

    response = hybrid_retriever.search(
        query=args.query,
        top_k=args.top_k,
    )

    print(
        "Indexed records:",
        f"{len(records):,}",
    )

    print(
        "Vector model:",
        vector_index.model_name,
    )

    print(
        "RRF k:",
        response.rrf_k,
    )

    print(
        "Candidate k:",
        response.candidate_k,
    )

    print(
        "BM25 candidates:",
        response.lexical_result_count,
    )

    print(
        "Vector candidates:",
        response.vector_result_count,
    )

    print(
        "Results:",
        response.result_count,
    )

    for result in response.results:
        print(f"\n[{result.rank}] rrf={result.score:.6f}")

        print(
            "Type:",
            result.record_type.value,
        )

        print(
            "Record:",
            result.record_id,
        )

        print(
            "BM25:",
            (f"rank={format_rank(result.lexical_rank)} score={format_score(result.lexical_score)}"),
        )

        print(
            "Vector:",
            (f"rank={format_rank(result.vector_rank)} score={format_score(result.vector_score)}"),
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
