"""Generate the production NCC XML structural inspection report."""

from pathlib import Path

from ncc_grounded_graph_rag.ingestion.xml_inspector import (
    inspect_xml_corpus,
    write_xml_inspection_report,
)


def main() -> None:
    """Inspect the public NCC XML corpus and save a JSON report."""
    project_root = Path(__file__).resolve().parents[1]
    corpus_root = project_root / "data" / "raw" / "ncc-2025-volume-one-v1.2"

    report = inspect_xml_corpus(
        xml_path=corpus_root / "contents.xml",
        schema_directory=corpus_root / "schema",
        image_directory=corpus_root / "images",
    )

    output_path = project_root / "artifacts" / "reports" / "xml_structure_report.json"

    write_xml_inspection_report(report, output_path)

    links = report.link_integrity
    schema = report.xsd_validation
    svg = report.svg_integrity

    print(f"Root element: {report.root_local_name}")
    print(f"Total elements: {report.total_elements:,}")
    print(f"Unique element types: {report.unique_element_types}")
    print(f"Unique IDs: {links.unique_ids:,}")
    print(f"Duplicate IDs: {len(links.duplicate_ids):,}")
    print(f"Internal fragment hrefs: {links.internal_fragment_occurrences:,}")
    print(f"Unresolved fragment targets: {links.unresolved_fragment_target_count:,}")
    print(f"Unresolved fragment occurrences: {links.unresolved_fragment_occurrences:,}")
    print(f"Unresolved reference targets: {len(links.unresolved_reference_targets):,}")
    print(f"Schema compiled: {schema.schema_compiled}")
    print(f"XML schema-valid: {schema.xml_valid}")
    print(f"Available SVG files: {svg.available_svg_files}")
    print(f"Missing SVG files: {len(svg.missing_svg_files)}")
    print(f"Report saved to: {output_path}")


if __name__ == "__main__":
    main()
