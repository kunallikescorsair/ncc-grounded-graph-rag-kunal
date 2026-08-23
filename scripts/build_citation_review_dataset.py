"""Build human-review data for grounded NCC citations."""

from __future__ import annotations

import argparse
from pathlib import Path

from ncc_grounded_graph_rag.evaluation.citation_faithfulness import (
    build_citation_review_items,
    write_citation_review_items,
)
from ncc_grounded_graph_rag.evaluation.grounded_qa import (
    GroundedQAEvaluationReport,
)
from ncc_grounded_graph_rag.validation.record_integrity import (
    load_canonical_records,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=("Build a human-review JSONL dataset for generated NCC citations.")
    )

    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help=("Grounded-QA JSON report path."),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=("Citation-review JSONL output path."),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=("Overwrite an existing review file."),
    )

    return parser.parse_args()


def _safe_model_name(
    model_name: str,
) -> str:
    """Convert a model name to a safe filename."""
    return model_name.replace("/", "_").replace(":", "_").replace(" ", "_")


def main() -> None:
    """Build the citation-faithfulness review dataset."""
    args = parse_args()

    project_root = Path(__file__).resolve().parents[1]

    if args.report is None:
        report_path = (
            project_root / "artifacts" / "reports" / ("grounded_qa_evaluation_gemma3_4b.json")
        )
    else:
        report_path = args.report

        if not report_path.is_absolute():
            report_path = project_root / report_path

    if not report_path.is_file():
        raise FileNotFoundError(f"Grounded-QA report does not exist: {report_path}")

    report = GroundedQAEvaluationReport.model_validate_json(report_path.read_text(encoding="utf-8"))

    canonical_records_path = project_root / "data" / "processed" / "canonical_records.jsonl"

    records = load_canonical_records(canonical_records_path)

    items = build_citation_review_items(
        report=report,
        records=records,
        source_report_path=str(report_path.relative_to(project_root)),
    )

    if args.output is None:
        safe_model_name = _safe_model_name(report.configuration.model_name)

        output_path = (
            project_root
            / "evaluation"
            / "reviews"
            / (f"grounded_qa_{safe_model_name}_review.jsonl")
        )
    else:
        output_path = args.output

        if not output_path.is_absolute():
            output_path = project_root / output_path

    write_citation_review_items(
        items=items,
        path=output_path,
        overwrite=args.overwrite,
    )

    query_ids = {item.query_id for item in items}

    claim_ids = {
        (
            item.query_id,
            item.claim_index,
        )
        for item in items
    }

    print(
        "Citation-review questions:",
        len(query_ids),
    )

    print(
        "Cited claims:",
        len(claim_ids),
    )

    print(
        "Claim-citation review items:",
        len(items),
    )

    print()

    print("Labels to assign manually:")

    print("  supported")

    print("  partially_supported")

    print("  unsupported")

    print("  not_assessable")

    print()

    print(
        "Review file saved to:",
        output_path,
    )


if __name__ == "__main__":
    main()
