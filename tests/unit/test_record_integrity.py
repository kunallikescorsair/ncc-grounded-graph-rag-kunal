"""Tests for canonical NCC record-integrity validation."""

from pathlib import Path

from ncc_grounded_graph_rag.ingestion.ncc_parser import (
    parse_canonical_records,
)
from ncc_grounded_graph_rag.schemas.evidence import (
    EvidenceType,
)
from ncc_grounded_graph_rag.validation.record_integrity import (
    validate_canonical_records,
)

_SAMPLE_XML = """
<ncc-volume id="volume-1" title="Test Volume">
  <ncc-section id="section-1">
    <sptc>A</sptc>
    <title>Section A</title>

    <clause id="clause-1">
      <sptc>A1G1</sptc>
      <title>Test clause</title>

      <content>
        <p id="xml-anchor-only">
          Base clause text.
        </p>

        <a href="#clause-1">
          Canonical link
        </a>

        <a href="#xml-anchor-only">
          XML-only link
        </a>

        <a href="#missing-target">
          Unresolved link
        </a>

        <a href="https://example.com">
          External link
        </a>

        <xref reference="xml-anchor-only" />
      </content>

      <table-reference
          id="table-reference-1"
          sptc="A1T1"
      >
        <title>Test table</title>

        <table id="table-1">
          <tbody>
            <tr>
              <td>One</td>
              <td>Two</td>
            </tr>
          </tbody>
        </table>
      </table-reference>

      <image-reference
          id="image-reference-1"
          num="Figure 1"
      >
        <title>Test figure</title>
        <img src="example.svg" />
      </image-reference>
    </clause>
  </ncc-section>
</ncc-volume>
""".strip()


def write_fixture(
    tmp_path: Path,
) -> tuple[Path, Path]:
    """Write XML and referenced SVG fixture files."""
    corpus_root = tmp_path / "corpus"
    image_directory = corpus_root / "images"

    image_directory.mkdir(
        parents=True,
    )

    xml_path = corpus_root / "contents.xml"

    xml_path.write_text(
        _SAMPLE_XML,
        encoding="utf-8",
    )

    (image_directory / "example.svg").write_text(
        "<svg />",
        encoding="utf-8",
    )

    return xml_path, corpus_root


def test_valid_records_pass_integrity_validation(
    tmp_path: Path,
) -> None:
    """Healthy canonical records should pass hard validation."""
    xml_path, _ = write_fixture(tmp_path)

    records = parse_canonical_records(xml_path)

    report = validate_canonical_records(
        records=records,
        xml_path=xml_path,
    )

    assert report.integrity_passed is True
    assert report.record_count == len(records)
    assert report.duplicate_record_ids == []
    assert report.duplicate_source_ids == []
    assert report.source_order_is_contiguous is True
    assert report.unresolved_parent_record_ids == {}
    assert report.parent_cycle_record_ids == []

    assert report.citation_path_mismatch_record_ids == []

    assert report.citation_render_mismatch_record_ids == []

    assert report.table_rows_on_non_table_record_ids == []

    assert report.missing_asset_paths == []

    hrefs = report.href_resolution

    assert hrefs.internal_href_values == 3
    assert hrefs.external_href_values == 1
    assert hrefs.canonical_target_values == 1
    assert hrefs.xml_only_target_values == 1
    assert hrefs.unresolved_source_target_values == 1

    references = report.reference_resolution

    assert references.stored_reference_values == 1
    assert references.canonical_target_values == 0
    assert references.xml_only_target_values == 1
    assert references.unresolved_source_target_values == 0


def test_broken_parent_fails_validation(
    tmp_path: Path,
) -> None:
    """A missing parent record must be treated as corruption."""
    xml_path, _ = write_fixture(tmp_path)

    records = parse_canonical_records(xml_path)

    clause_index = next(
        index for index, record in enumerate(records) if record.record_type is EvidenceType.CLAUSE
    )

    records[clause_index] = records[clause_index].model_copy(
        update={
            "parent_record_id": "missing-parent",
        }
    )

    report = validate_canonical_records(
        records=records,
        xml_path=xml_path,
    )

    assert report.integrity_passed is False

    assert report.unresolved_parent_record_ids["clause-1"] == "missing-parent"


def test_non_table_record_cannot_own_rows(
    tmp_path: Path,
) -> None:
    """Structured table rows must remain on table records only."""
    xml_path, _ = write_fixture(tmp_path)

    records = parse_canonical_records(xml_path)

    volume_index = next(
        index for index, record in enumerate(records) if record.record_type is EvidenceType.VOLUME
    )

    volume = records[volume_index]

    records[volume_index] = volume.model_copy(
        update={
            "table_rows": [["Bad ownership"]],
        }
    )

    report = validate_canonical_records(
        records=records,
        xml_path=xml_path,
    )

    assert report.integrity_passed is False

    assert "volume-1" in report.table_rows_on_non_table_record_ids


def test_missing_asset_fails_validation(
    tmp_path: Path,
) -> None:
    """Missing local evidence assets must fail validation."""
    xml_path, corpus_root = write_fixture(tmp_path)

    records = parse_canonical_records(xml_path)

    (corpus_root / "images" / "example.svg").unlink()

    report = validate_canonical_records(
        records=records,
        xml_path=xml_path,
    )

    assert report.integrity_passed is False

    assert report.missing_asset_paths == ["example.svg"]


def test_source_order_corruption_is_detected(
    tmp_path: Path,
) -> None:
    """Canonical document order must remain contiguous."""
    xml_path, _ = write_fixture(tmp_path)

    records = parse_canonical_records(xml_path)

    records[1] = records[1].model_copy(
        update={
            "source_order": 99,
        }
    )

    report = validate_canonical_records(
        records=records,
        xml_path=xml_path,
    )

    assert report.integrity_passed is False
    assert report.source_order_is_contiguous is False
