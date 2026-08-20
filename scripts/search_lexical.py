"""Search canonical NCC evidence using deterministic BM25."""

import argparse
from pathlib import Path

from ncc_grounded_graph_rag.retrieval.lexical import (
    BM25LexicalRetriever,
)
from ncc_grounded_graph_rag.retrieval.scope import (
    select_answer_bearing_records,
)
from ncc_grounded_graph_rag.validation.record_integrity import (
    load_canonical_records,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=("Search NCC canonical evidence using BM25 lexical retrieval.")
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
        help="Maximum number of results to return.",
    )

    return parser.parse_args()


def make_snippet(
    text: str,
    max_length: int = 240,
) -> str:
    """Create a compact single-line evidence preview."""
    normalized = " ".join(text.split())

    if len(normalized) <= max_length:
        return normalized

    return normalized[: max_length - 3].rstrip() + "..."


def main() -> None:
    """Run lexical search against canonical NCC records."""
    args = parse_args()

    project_root = Path(__file__).resolve().parents[1]

    canonical_records_path = project_root / "data" / "processed" / "canonical_records.jsonl"

    all_records = load_canonical_records(canonical_records_path)

    records = select_answer_bearing_records(all_records)
    retriever = BM25LexicalRetriever(records)

    response = retriever.search(
        query=args.query,
        top_k=args.top_k,
    )

    print(
        "Indexed records:",
        f"{retriever.document_count:,}",
    )

    print(
        "Average document length:",
        f"{retriever.average_document_length:.2f}",
    )

    print(
        "Query terms:",
        ", ".join(response.normalized_query_terms) or "(none)",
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

        print(
            "Matched:",
            ", ".join(result.matched_terms),
        )

        snippet = make_snippet(result.text)

        if snippet:
            print(
                "Text:",
                snippet,
            )


if __name__ == "__main__":
    main()
