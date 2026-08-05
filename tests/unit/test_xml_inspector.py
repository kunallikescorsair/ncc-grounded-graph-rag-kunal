"""Tests for production XML corpus inspection."""

from pathlib import Path

from ncc_grounded_graph_rag.ingestion.xml_inspector import (
    inspect_xml_corpus,
    local_name,
)


def test_local_name_removes_namespace() -> None:
    """Namespace-qualified names should return their local component."""
    assert local_name("{https://example.com}clause") == "clause"
    assert local_name("clause") == "clause"


def test_inspect_xml_corpus(tmp_path: Path) -> None:
    """Inspection should report identifiers, links and SVG assets."""
    corpus_root = tmp_path / "corpus"
    schema_directory = corpus_root / "schema"
    image_directory = corpus_root / "images"

    schema_directory.mkdir(parents=True)
    image_directory.mkdir(parents=True)

    xml_path = corpus_root / "contents.xml"

    xml_path.write_text(
        """
        <root id="root-id">
          <item id="item-id" />
          <a href="#item-id">Resolved</a>
          <a href="#missing-id">Unresolved</a>
          <a href="https://example.com">External</a>
          <xref reference="item-id" />
          <image src="images/example.svg" />
        </root>
        """.strip(),
        encoding="utf-8",
    )

    (image_directory / "example.svg").write_text(
        "<svg />",
        encoding="utf-8",
    )

    (schema_directory / "ncc.xsd").write_text(
        """
        <xs:schema
            xmlns:xs="http://www.w3.org/2001/XMLSchema"
            elementFormDefault="qualified"
        >
          <xs:element name="root" type="xs:anyType" />
        </xs:schema>
        """.strip(),
        encoding="utf-8",
    )

    report = inspect_xml_corpus(
        xml_path=xml_path,
        schema_directory=schema_directory,
        image_directory=image_directory,
    )

    links = report.link_integrity
    svg = report.svg_integrity

    assert report.root_local_name == "root"
    assert report.total_elements == 7

    assert links.id_occurrences == 2
    assert links.unique_ids == 2
    assert links.duplicate_ids == []

    assert links.href_occurrences == 3
    assert links.internal_fragment_occurrences == 2
    assert links.external_href_occurrences == 1
    assert links.unresolved_fragment_targets == ["missing-id"]
    assert links.unresolved_fragment_occurrences == 1

    assert links.reference_occurrences == 1
    assert links.unresolved_reference_targets == []

    assert svg.available_svg_files == 1
    assert svg.missing_svg_files == []
    assert svg.unreferenced_svg_files == []

    assert report.xsd_validation.schema_compiled is True
    assert report.xsd_validation.xml_valid is True


def test_duplicate_ids_are_reported(tmp_path: Path) -> None:
    """Duplicate IDs should be recorded rather than silently discarded."""
    corpus_root = tmp_path / "corpus"
    schema_directory = corpus_root / "schema"
    image_directory = corpus_root / "images"

    schema_directory.mkdir(parents=True)
    image_directory.mkdir(parents=True)

    xml_path = corpus_root / "contents.xml"

    xml_path.write_text(
        """
        <root id="duplicate">
          <item id="duplicate" />
        </root>
        """.strip(),
        encoding="utf-8",
    )

    (schema_directory / "ncc.xsd").write_text(
        """
        <xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">
          <xs:element name="root" type="xs:anyType" />
        </xs:schema>
        """.strip(),
        encoding="utf-8",
    )

    report = inspect_xml_corpus(
        xml_path=xml_path,
        schema_directory=schema_directory,
        image_directory=image_directory,
    )

    assert report.link_integrity.duplicate_ids == ["duplicate"]
