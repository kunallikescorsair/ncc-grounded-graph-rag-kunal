"""Inspect canonical NCC records when authoring retrieval benchmarks."""

import argparse
from pathlib import Path

from ncc_grounded_graph_rag.retrieval.scope import (
    select_answer_bearing_records,
)
from ncc_grounded_graph_rag.validation.record_integrity import (
    load_canonical_records,
)


def parse_args() -> argparse.Namespace:
    """Parse record-inspection arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Find answer-bearing canonical NCC records for golden retrieval benchmark authoring."
        )
    )

    parser.add_argument(
        "term",
        help=("Case-insensitive term matched against SPTC, title, citation and text."),
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Maximum matching records to display.",
    )

    return parser.parse_args()


def contains_term(
    term: str,
    values: list[str | None],
) -> bool:
    """Return whether any searchable value contains the term."""
    normalized_term = term.casefold()

    return any(normalized_term in value.casefold() for value in values if value)


def make_snippet(
    text: str,
    max_length: int = 300,
) -> str:
    """Create a compact evidence preview."""
    normalized = " ".join(text.split())

    if len(normalized) <= max_length:
        return normalized

    return normalized[: max_length - 3].rstrip() + "..."


def main() -> None:
    """Search canonical records for benchmark candidates."""
    args = parse_args()

    if args.limit < 1:
        raise ValueError("limit must be greater than or equal to 1")

    project_root = Path(__file__).resolve().parents[1]

    records_path = project_root / "data" / "processed" / "canonical_records.jsonl"

    all_records = load_canonical_records(records_path)

    records = select_answer_bearing_records(all_records)

    matches = [
        record
        for record in records
        if contains_term(
            args.term,
            [
                record.sptc,
                record.number,
                record.title,
                record.citation,
                record.text,
            ],
        )
    ]

    print(
        "Retrieval corpus:",
        f"{len(records):,}",
    )

    print(
        "Matches:",
        len(matches),
    )

    for index, record in enumerate(
        matches[: args.limit],
        start=1,
    ):
        print(f"\n[{index}]")

        print(
            "Record ID:",
            record.record_id,
        )

        print(
            "Type:",
            record.record_type.value,
        )

        print(
            "SPTC:",
            record.sptc or "-",
        )

        print(
            "Title:",
            record.title or "-",
        )

        print(
            "Citation:",
            record.citation,
        )

        snippet = make_snippet(record.text)

        if snippet:
            print(
                "Text:",
                snippet,
            )


if __name__ == "__main__":
    main()
