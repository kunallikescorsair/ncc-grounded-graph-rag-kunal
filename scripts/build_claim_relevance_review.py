"""Build human-review data for generated claim relevance."""

from __future__ import annotations

import argparse
from pathlib import Path

from ncc_grounded_graph_rag.evaluation.answer_relevance import (
    build_claim_relevance_review_items,
    write_claim_relevance_review_items,
)
from ncc_grounded_graph_rag.evaluation.citation_faithfulness import (
    load_citation_review_items,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=("Build a human-review JSONL dataset for generated claim relevance.")
    )

    parser.add_argument(
        "--citation-review",
        type=Path,
        default=Path("evaluation/reviews/grounded_qa_gemma3_4b_review.jsonl"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("evaluation/reviews/grounded_qa_gemma3_4b_relevance_review.jsonl"),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    return parser.parse_args()


def main() -> None:
    """Build claim relevance review data."""
    args = parse_args()

    project_root = Path(__file__).resolve().parents[1]

    citation_review_path = args.citation_review

    if not citation_review_path.is_absolute():
        citation_review_path = project_root / citation_review_path

    output_path = args.output

    if not output_path.is_absolute():
        output_path = project_root / output_path

    citation_items = load_citation_review_items(citation_review_path)

    items = build_claim_relevance_review_items(citation_items)

    write_claim_relevance_review_items(
        items=items,
        path=output_path,
        overwrite=args.overwrite,
    )

    print(
        "Claim relevance review items:",
        len(items),
    )

    print()

    print("Labels to assign manually:")

    print("  relevant")
    print("  partially_relevant")
    print("  irrelevant")

    print()

    print(
        "Review file saved to:",
        output_path,
    )


if __name__ == "__main__":
    main()
