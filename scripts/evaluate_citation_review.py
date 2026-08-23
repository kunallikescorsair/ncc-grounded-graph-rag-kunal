"""Evaluate manually labelled NCC citation-faithfulness reviews."""

from __future__ import annotations

import argparse
from pathlib import Path

from ncc_grounded_graph_rag.evaluation.citation_faithfulness import (
    evaluate_citation_reviews,
    load_citation_review_items,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=("Evaluate manually labelled NCC citation reviews.")
    )

    parser.add_argument(
        "review_path",
        type=Path,
        help=("Citation-review JSONL path."),
    )

    return parser.parse_args()


def main() -> None:
    """Calculate human citation-faithfulness metrics."""
    args = parse_args()

    project_root = Path(__file__).resolve().parents[1]

    review_path = args.review_path

    if not review_path.is_absolute():
        review_path = project_root / review_path

    items = load_citation_review_items(review_path)

    metrics = evaluate_citation_reviews(items)

    print(
        "Citation review items:",
        metrics.item_count,
    )

    print(
        "Reviewed:",
        metrics.reviewed_count,
    )

    print(
        "Unreviewed:",
        metrics.unreviewed_count,
    )

    print(
        "Review coverage:",
        f"{metrics.review_coverage:.3f}",
    )

    print()

    print("Human labels")

    print(
        "  Supported:",
        metrics.supported_count,
    )

    print(
        "  Partially supported:",
        (metrics.partially_supported_count),
    )

    print(
        "  Unsupported:",
        metrics.unsupported_count,
    )

    print(
        "  Not assessable:",
        metrics.not_assessable_count,
    )

    print()

    print("Faithfulness")

    print(
        "  Strict support rate:",
        (f"{metrics.strict_support_rate:.3f}"),
    )

    print(
        "  Lenient support rate:",
        (f"{metrics.lenient_support_rate:.3f}"),
    )

    print(
        "  Unsupported rate:",
        (f"{metrics.unsupported_rate:.3f}"),
    )


if __name__ == "__main__":
    main()
