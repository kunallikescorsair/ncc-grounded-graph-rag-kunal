"""Tests for canonical NCC evidence-record parsing."""

from pathlib import Path

from ncc_grounded_graph_rag.ingestion.ncc_parser import (
    extract_owned_text,
    parse_canonical_records,
    parse_ncc_xml,
)
from ncc_grounded_graph_rag.schemas.evidence import (
    EvidenceRecord,
    EvidenceType,
)

_SAMPLE_XML = """
<ncc-volume id="volume-1" title="NCC Test Volume">
  <ncc-section id="section-1">
    <sptc>A</sptc>
    <title>Test Section</title>

    <part id="part-1">
      <sptc>A1</sptc>
      <title>Test Part</title>

      <clause id="clause-1">
        <sptc>A1G1</sptc>
        <title>Application</title>

        <content>
          <p>This is the base clause text.</p>
        </content>

        <clause-variation
            id="clause-variation-1"
            state="NSW"
        >
          <title>NSW variation</title>

          <content>
            <p>This is NSW-only variation text.</p>
          </content>
        </clause-variation>

        <subclause
            id="subclause-1"
            num="1"
            state="active"
            title="First requirement"
        >
          <content>
            <p>This is the subclause text.</p>
          </content>

          <a href="#clause-1">Clause link</a>
        </subclause>

        <table-reference
            id="table-reference-1"
            num="Table A1"
            sptc="A1T1"
        >
          <title>Example table</title>

          <table id="table-1">
            <thead>
              <tr>
                <th>Class</th>
                <th>Requirement</th>
              </tr>
            </thead>

            <tbody>
              <tr>
                <td>1</td>
                <td>Required</td>
              </tr>
            </tbody>
          </table>
        </table-reference>

        <table-reference
            id="blank-table-reference"
            num="Table A2"
            sptc="A1T2"
        >
          <title>
            This table reference has been deliberately left blank
          </title>
        </table-reference>

        <image-reference
            id="image-reference-1"
            num="Figure A1"
        >
          <title>Example figure</title>
          <img src="images/example.svg" />
        </image-reference>

        <callout id="callout-1">
          <content>
            <p>Important explanatory material.</p>
          </content>
        </callout>
      </clause>
    </part>
  </ncc-section>

  <ncc-glossary id="glossary-1">
    <glossentry id="glossary-entry-1">
      <glossterm>building</glossterm>

      <glossdef>
        <p>A structure used for a defined purpose.</p>
      </glossdef>
    </glossentry>
  </ncc-glossary>
</ncc-volume>
""".strip()


def write_sample_xml(tmp_path: Path) -> Path:
    """Write the reusable NCC fixture XML."""
    xml_path = tmp_path / "contents.xml"

    xml_path.write_text(
        _SAMPLE_XML,
        encoding="utf-8",
    )

    return xml_path


def record_by_id(
    records: list[EvidenceRecord],
    record_id: str,
) -> EvidenceRecord:
    """Return one canonical evidence record by its ID."""
    return next(record for record in records if record.record_id == record_id)


def test_clause_text_excludes_nested_records(
    tmp_path: Path,
) -> None:
    """Base clause text must not absorb nested record text."""
    xml_path = write_sample_xml(tmp_path)
    xml_tree = parse_ncc_xml(xml_path)

    clause = xml_tree.find(".//clause")

    assert clause is not None

    text = extract_owned_text(clause)

    assert "This is the base clause text." in text
    assert "NSW-only variation text" not in text
    assert "subclause text" not in text
    assert "Example table" not in text
    assert "Example figure" not in text
    assert "Important explanatory material" not in text


def test_parse_canonical_records_preserves_hierarchy(
    tmp_path: Path,
) -> None:
    """Canonical records should retain IDs and parent relationships."""
    xml_path = write_sample_xml(tmp_path)
    records = parse_canonical_records(xml_path)

    clause = record_by_id(
        records,
        "clause-1",
    )

    subclause = record_by_id(
        records,
        "subclause-1",
    )

    variation = record_by_id(
        records,
        "clause-variation-1",
    )

    assert clause.record_type is EvidenceType.CLAUSE
    assert clause.parent_record_id == "part-1"
    assert clause.sptc == "A1G1"
    assert clause.title == "Application"

    assert subclause.record_type is EvidenceType.SUBCLAUSE
    assert subclause.parent_record_id == "clause-1"
    assert subclause.number == "1"
    assert subclause.title == "First requirement"
    assert subclause.state == "active"

    assert variation.record_type is EvidenceType.CLAUSE_VARIATION
    assert variation.parent_record_id == "clause-1"
    assert variation.is_variation is True
    assert variation.state == "NSW"


def test_citation_path_contains_structural_context(
    tmp_path: Path,
) -> None:
    """Evidence citations should retain the document hierarchy."""
    xml_path = write_sample_xml(tmp_path)
    records = parse_canonical_records(xml_path)

    subclause = record_by_id(
        records,
        "subclause-1",
    )

    labels = [segment.label for segment in subclause.citation_path]

    assert labels == [
        "NCC Test Volume",
        "A Test Section",
        "A1 Test Part",
        "A1G1 Application",
        "1 First requirement",
    ]

    assert subclause.citation == (
        "NCC Test Volume > A Test Section > A1 Test Part > A1G1 Application > 1 First requirement"
    )


def test_table_rows_and_blank_reference_are_preserved(
    tmp_path: Path,
) -> None:
    """Structured tables and deliberate blanks must both survive."""
    xml_path = write_sample_xml(tmp_path)
    records = parse_canonical_records(xml_path)

    volume = record_by_id(
        records,
        "volume-1",
    )

    table_reference = record_by_id(
        records,
        "table-reference-1",
    )

    blank_reference = record_by_id(
        records,
        "blank-table-reference",
    )

    assert volume.table_rows == []

    assert table_reference.record_type is EvidenceType.TABLE_REFERENCE

    assert table_reference.table_rows == [
        ["Class", "Requirement"],
        ["1", "Required"],
    ]

    assert blank_reference.table_rows == []

    assert blank_reference.title == ("This table reference has been deliberately left blank")


def test_links_assets_and_glossary_are_extracted(
    tmp_path: Path,
) -> None:
    """Links, SVG assets and glossary evidence should be retained."""
    xml_path = write_sample_xml(tmp_path)
    records = parse_canonical_records(xml_path)

    subclause = record_by_id(
        records,
        "subclause-1",
    )

    image = record_by_id(
        records,
        "image-reference-1",
    )

    glossary_entry = record_by_id(
        records,
        "glossary-entry-1",
    )

    assert subclause.hrefs == ["#clause-1"]

    assert image.record_type is EvidenceType.IMAGE_REFERENCE
    assert image.asset_paths == ["images/example.svg"]

    assert "building" in glossary_entry.text

    assert "A structure used for a defined purpose." in glossary_entry.text


def test_callout_is_preserved_as_separate_record(
    tmp_path: Path,
) -> None:
    """Callout text should be preserved outside the parent clause."""
    xml_path = write_sample_xml(tmp_path)
    records = parse_canonical_records(xml_path)

    callout = record_by_id(
        records,
        "callout-1",
    )

    clause = record_by_id(
        records,
        "clause-1",
    )

    assert callout.record_type is EvidenceType.CALLOUT
    assert callout.parent_record_id == "clause-1"

    assert callout.text == "Important explanatory material."

    assert "Important explanatory material." not in clause.text


def test_source_order_is_deterministic(
    tmp_path: Path,
) -> None:
    """Repeated parsing should produce identical ordered records."""
    xml_path = write_sample_xml(tmp_path)

    first_records = parse_canonical_records(xml_path)
    second_records = parse_canonical_records(xml_path)

    first_ids = [record.record_id for record in first_records]

    second_ids = [record.record_id for record in second_records]

    assert first_ids == second_ids

    assert [record.source_order for record in first_records] == list(range(len(first_records)))


def test_expected_fixture_record_types_are_created(
    tmp_path: Path,
) -> None:
    """The fixture should create all expected canonical record types."""
    xml_path = write_sample_xml(tmp_path)
    records = parse_canonical_records(xml_path)

    record_types = {record.record_type for record in records}

    assert EvidenceType.VOLUME in record_types
    assert EvidenceType.SECTION in record_types
    assert EvidenceType.PART in record_types
    assert EvidenceType.CLAUSE in record_types
    assert EvidenceType.CLAUSE_VARIATION in record_types
    assert EvidenceType.SUBCLAUSE in record_types
    assert EvidenceType.TABLE_REFERENCE in record_types
    assert EvidenceType.IMAGE_REFERENCE in record_types
    assert EvidenceType.CALLOUT in record_types
    assert EvidenceType.GLOSSARY in record_types
    assert EvidenceType.GLOSSARY_ENTRY in record_types
