"""Validate generated canonical NCC evidence records."""

from pathlib import Path

from ncc_grounded_graph_rag.schemas.record_integrity import (
    CanonicalRecordIntegrityReport,
)
from ncc_grounded_graph_rag.validation.record_integrity import (
    load_canonical_records,
    validate_canonical_records,
)


def main() -> None:
    """Validate the canonical JSONL artifact and save a report."""
    project_root = Path(__file__).resolve().parents[1]

    corpus_root = project_root / "data" / "raw" / "ncc-2025-volume-one-v1.2"

    xml_path = corpus_root / "contents.xml"

    canonical_records_path = project_root / "data" / "processed" / "canonical_records.jsonl"

    report_path = project_root / "artifacts" / "reports" / "canonical_record_integrity.json"

    records = load_canonical_records(canonical_records_path)

    report: CanonicalRecordIntegrityReport = validate_canonical_records(
        records=records,
        xml_path=xml_path,
        canonical_records_path=(canonical_records_path),
    )

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path.write_text(
        report.model_dump_json(indent=2),
        encoding="utf-8",
    )

    hrefs = report.href_resolution
    references = report.reference_resolution

    print(
        "Integrity passed:",
        report.integrity_passed,
    )
    print(
        "Canonical records:",
        f"{report.record_count:,}",
    )
    print(
        "Unique record IDs:",
        f"{report.unique_record_ids:,}",
    )
    print(
        "Generated identifiers:",
        f"{report.generated_identifier_count:,}",
    )
    print(
        "Source order contiguous:",
        report.source_order_is_contiguous,
    )
    print(
        "Duplicate record IDs:",
        len(report.duplicate_record_ids),
    )
    print(
        "Duplicate source IDs:",
        len(report.duplicate_source_ids),
    )
    print(
        "Unresolved parents:",
        len(report.unresolved_parent_record_ids),
    )
    print(
        "Parent cycles:",
        len(report.parent_cycle_record_ids),
    )
    print(
        "Citation-path mismatches:",
        len(report.citation_path_mismatch_record_ids),
    )
    print(
        "Citation-render mismatches:",
        len(report.citation_render_mismatch_record_ids),
    )
    print(
        "Invalid table ownership:",
        len(report.table_rows_on_non_table_record_ids),
    )
    print(
        "Missing assets:",
        len(report.missing_asset_paths),
    )

    print("\nStored href resolution:")
    print(
        "  Internal:",
        f"{hrefs.internal_href_values:,}",
    )
    print(
        "  External:",
        f"{hrefs.external_href_values:,}",
    )
    print(
        "  Canonical targets:",
        f"{hrefs.canonical_target_values:,}",
    )
    print(
        "  XML-only targets:",
        f"{hrefs.xml_only_target_values:,}",
    )
    print(
        "  Unresolved source targets:",
        f"{hrefs.unresolved_source_target_values:,}",
    )

    print("\nExplicit reference resolution:")
    print(
        "  Stored:",
        f"{references.stored_reference_values:,}",
    )
    print(
        "  Canonical targets:",
        f"{references.canonical_target_values:,}",
    )
    print(
        "  XML-only targets:",
        f"{references.xml_only_target_values:,}",
    )
    print(
        "  Unresolved source targets:",
        f"{references.unresolved_source_target_values:,}",
    )

    print("\nEmpty-text records by type:")

    for record_type, count in report.empty_text_records_by_type.items():
        print(f"  {record_type:<30} {count:>6,}")

    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()
