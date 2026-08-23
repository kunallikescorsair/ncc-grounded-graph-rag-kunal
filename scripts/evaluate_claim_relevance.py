"""Evaluate manually reviewed generated-claim relevance."""

from __future__ import annotations

import argparse
from pathlib import Path

from ncc_grounded_graph_rag.evaluation.answer_relevance import (
    evaluate_claim_relevance,
    load_claim_relevance_review_items,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=("Evaluate manually reviewed generated-claim relevance.")
    )

    parser.add_argument(
        "review_path",
        type=Path,
    )

    return parser.parse_args()


def main() -> None:
    """Calculate relevance metrics."""
    args = parse_args()

    project_root = Path(__file__).resolve().parents[1]

    review_path = args.review_path

    if not review_path.is_absolute():
        review_path = project_root / review_path

    items = load_claim_relevance_review_items(review_path)

    report = evaluate_claim_relevance(items)

    metrics = report.metrics

    print("Claim relevance review")

    print(
        "Claims:",
        metrics.claim_count,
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
    print("Relevance outcomes")

    print(
        "  Relevant:",
        metrics.relevant_count,
    )

    print(
        "  Partially relevant:",
        metrics.partially_relevant_count,
    )

    print(
        "  Irrelevant:",
        metrics.irrelevant_count,
    )

    print()
    print("Relevance rates")

    print(
        "  Relevant:",
        f"{metrics.relevant_rate:.3f}",
    )

    print(
        "  Partially relevant:",
        (f"{metrics.partially_relevant_rate:.3f}"),
    )

    print(
        "  Irrelevant:",
        f"{metrics.irrelevant_rate:.3f}",
    )

    print()
    print("Combined grounding + relevance")

    print(
        "  Grounded and relevant:",
        (f"{metrics.grounded_and_relevant_count}/{metrics.reviewed_count}"),
    )

    print(
        "  Grounded and relevant rate:",
        (f"{metrics.grounded_and_relevant_rate:.3f}"),
    )

    print()
    print("Irrelevant claims")

    irrelevant = [item for item in report.claims if item.label == "irrelevant"]

    if not irrelevant:
        print("  None")
        return

    for item in irrelevant:
        print(f"  {item.review_id}: {item.claim_text}")


if __name__ == "__main__":
    main()
