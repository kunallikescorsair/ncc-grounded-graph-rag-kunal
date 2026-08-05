"""Build deterministic canonical NCC evidence records."""

import json
from collections import Counter
from pathlib import Path

from ncc_grounded_graph_rag.ingestion.ncc_parser import (
    parse_canonical_records,
)
from ncc_grounded_graph_rag.schemas.evidence import (
    CanonicalRecordSummary,
    EvidenceRecord,
)


def write_jsonl(
    output_path: Path,
    records: list[EvidenceRecord],
) -> None:
    """Write canonical evidence records as deterministic JSON Lines."""
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as output_file:
        for record in records:
            payload = record.model_dump(mode="json")

            serialised_record = json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
            )

            output_file.write(serialised_record)
            output_file.write("\n")


def main() -> None:
    """Build and persist canonical NCC evidence records."""
    project_root = Path(__file__).resolve().parents[1]

    xml_path = project_root / "data" / "raw" / "ncc-2025-volume-one-v1.2" / "contents.xml"

    output_path = project_root / "data" / "processed" / "canonical_records.jsonl"

    summary_path = project_root / "artifacts" / "reports" / "canonical_records_summary.json"

    records = parse_canonical_records(xml_path)

    write_jsonl(
        output_path=output_path,
        records=records,
    )

    type_counts = Counter(record.record_type.value for record in records)

    records_by_type = {record_type: type_counts[record_type] for record_type in sorted(type_counts)}

    summary = CanonicalRecordSummary(
        source_path=str(xml_path.resolve()),
        output_path=str(output_path.resolve()),
        record_count=len(records),
        records_by_type=records_by_type,
        generated_identifier_count=sum(record.source_id is None for record in records),
        empty_text_record_count=sum(not record.text for record in records),
    )

    summary_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_path.write_text(
        summary.model_dump_json(indent=2),
        encoding="utf-8",
    )

    print(f"Canonical records: {summary.record_count:,}")
    print(f"Generated identifiers: {summary.generated_identifier_count:,}")
    print(f"Empty-text records: {summary.empty_text_record_count:,}")

    print("\nRecords by type:")

    for record_type, count in summary.records_by_type.items():
        print(f"  {record_type:<30} {count:>6,}")

    print(f"\nJSONL saved to: {output_path}")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
