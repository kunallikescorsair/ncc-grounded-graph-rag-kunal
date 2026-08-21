"""Search NCC evidence with BGE and graph-aware expansion."""

import argparse
from pathlib import Path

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


def parse_args() -> argparse.Namespace:
    """Parse graph-context search arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Retrieve NCC evidence with BGE and expand context through the knowledge graph."
        )
    )

    parser.add_argument(
        "query",
        type=str,
        help="Search query.",
    )

    parser.add_argument(
        "--seed-k",
        type=int,
        default=DEFAULT_SEED_K,
        help="Number of BGE seed records.",
    )

    parser.add_argument(
        "--context-limit",
        type=int,
        default=DEFAULT_CONTEXT_LIMIT,
        help="Maximum number of final context records.",
    )

    parser.add_argument(
        "--device",
        default=None,
        help=("Optional torch device such as 'cpu', 'mps' or 'cuda'."),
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
    """Run BGE-seeded graph-aware NCC retrieval."""
    args = parse_args()

    project_root = Path(__file__).resolve().parents[1]

    canonical_records_path = project_root / "data" / "processed" / "canonical_records.jsonl"

    vector_index_path = project_root / "artifacts" / "indexes" / "ncc_bge_small_en_v1_5.npz"

    all_records = load_canonical_records(canonical_records_path)

    retrieval_records = select_answer_bearing_records(all_records)

    graph, _ = build_ncc_graph(all_records)

    vector_index = load_vector_index(vector_index_path)

    encoder = SentenceTransformerBGEEncoder(
        model_name=vector_index.model_name,
        query_prefix=vector_index.query_prefix,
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

    response = graph_retriever.search(args.query)

    print(
        "Canonical graph records:",
        f"{len(all_records):,}",
    )

    print(
        "Vector retrieval records:",
        f"{len(retrieval_records):,}",
    )

    print(
        "BGE seeds:",
        response.seed_count,
    )

    print(
        "Context records:",
        response.context_count,
    )

    print(
        "Context limit:",
        response.context_limit,
    )

    for rank, evidence in enumerate(
        response.evidence,
        start=1,
    ):
        print(f"\n[{rank}]")

        print(
            "Type:",
            evidence.record_type.value,
        )

        print(
            "Record:",
            evidence.record_id,
        )

        origins = ", ".join(
            (f"{origin.source}(seed={origin.seed_rank}, d={origin.graph_distance})")
            for origin in evidence.origins
        )

        print(
            "Origins:",
            origins,
        )

        print(
            "Citation:",
            evidence.citation,
        )

        snippet = make_snippet(evidence.text)

        if snippet:
            print(
                "Text:",
                snippet,
            )


if __name__ == "__main__":
    main()
