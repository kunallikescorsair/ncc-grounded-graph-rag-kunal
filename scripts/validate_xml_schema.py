"""Report the supplied NCC XSD compilation and validation status."""

from pathlib import Path

from ncc_grounded_graph_rag.ingestion.xml_inspector import (
    parse_xml,
    validate_xml_schema,
)


def main() -> None:
    """Attempt to validate contents.xml against the supplied ncc.xsd."""
    project_root = Path(__file__).resolve().parents[1]
    corpus_root = project_root / "data" / "raw" / "ncc-2025-volume-one-v1.2"

    xml_tree = parse_xml(corpus_root / "contents.xml")
    result = validate_xml_schema(
        xml_tree,
        corpus_root / "schema" / "ncc.xsd",
    )

    print(f"Schema: {result.schema_path}")
    print(f"Schema compiled: {result.schema_compiled}")
    print(f"XML valid: {result.xml_valid}")

    if result.errors:
        print("\nSchema/validation errors:")

        for error in result.errors:
            print(f"- {error}")


if __name__ == "__main__":
    main()
