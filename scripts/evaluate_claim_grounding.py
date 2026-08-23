"""Evaluate claim-level grounding from human citation reviews."""

from __future__ import annotations

import argparse
from pathlib import Path

from ncc_grounded_graph_rag.evaluation.citation_faithfulness import (
    load_citation_review_items,
)
from ncc_grounded_graph_rag.evaluation.claim_grounding import (
    evaluate_claim_grounding,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=("Evaluate claim-level grounding from manually reviewed citations.")
    )

    parser.add_argument(
        "review_path",
        type=Path,
        help=("Citation-review JSONL path."),
    )

    return parser.parse_args()


def main() -> None:
    """Calculate and display claim-level grounding metrics."""
    args = parse_args()

    project_root = Path(__file__).resolve().parents[1]

    review_path = args.review_path

    if not review_path.is_absolute():
        review_path = project_root / review_path

    items = load_citation_review_items(review_path)

    report = evaluate_claim_grounding(items)

    metrics = report.metrics

    print("Claim-level grounding review")

    print(
        "Claims:",
        metrics.claim_count,
    )

    print()

    print("Claim outcomes")

    print(
        "  Directly supported:",
        (metrics.supported_claim_count),
    )

    print(
        "  Partially supported only:",
        (metrics.partially_supported_claim_count),
    )

    print(
        "  Unsupported only:",
        (metrics.unsupported_claim_count),
    )

    print(
        "  Not assessable only:",
        (metrics.not_assessable_claim_count),
    )

    print()

    print("Claim rates")

    print(
        "  Directly supported:",
        (f"{metrics.directly_supported_claim_rate:.3f}"),
    )

    print(
        "  Partially supported only:",
        (f"{metrics.partially_supported_only_claim_rate:.3f}"),
    )

    print(
        "  Unsupported only:",
        (f"{metrics.unsupported_only_claim_rate:.3f}"),
    )

    print(
        "  Not assessable only:",
        (f"{metrics.not_assessable_only_claim_rate:.3f}"),
    )

    print()

    print("Over-citation")

    print(
        "  Over-cited claims:",
        (f"{metrics.over_cited_claim_count}/{metrics.claim_count}"),
    )

    print(
        "  Over-cited claim rate:",
        (f"{metrics.over_cited_claim_rate:.3f}"),
    )

    print()

    print("Unsupported-only claims")

    unsupported_claims = [claim for claim in report.claims if claim.label == "unsupported"]

    if not unsupported_claims:
        print("  None")
        return

    for claim in unsupported_claims:
        print(f"  {claim.claim_id}: {claim.claim_text}")


if __name__ == "__main__":
    main()
