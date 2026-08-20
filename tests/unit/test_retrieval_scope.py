"""Tests for answer-bearing NCC retrieval scope."""

from pathlib import Path

from ncc_grounded_graph_rag.ingestion.ncc_parser import (
    parse_canonical_records,
)
from ncc_grounded_graph_rag.retrieval.scope import (
    ANSWER_BEARING_EVIDENCE_TYPES,
    is_answer_bearing_type,
    select_answer_bearing_records,
)
from ncc_grounded_graph_rag.schemas.evidence import (
    EvidenceType,
)

_SAMPLE_XML = """
<ncc-volume id="volume-1" title="Test Volume">
  <ncc-section id="section-1">
    <sptc>A</sptc>
    <title>General provisions</title>

    <clause id="clause-fire">
      <sptc>A1G1</sptc>
      <title>Fire resistance</title>

      <content>
        <p>
          Fire resistant construction must maintain
          structural stability.
        </p>
      </content>
    </clause>

    <clause id="clause-access">
      <sptc>A1G2</sptc>
      <title>Accessible facilities</title>

      <content>
        <p>
          Accessible facilities must be provided
          where required.
        </p>
      </content>
    </clause>
  </ncc-section>
</ncc-volume>
""".strip()


def test_answer_bearing_scope_has_expected_types() -> None:
    """The text-retrieval policy should be explicit and stable."""
    assert {
        EvidenceType.CLAUSE,
        EvidenceType.SUBCLAUSE,
        EvidenceType.CLAUSE_VARIATION,
        EvidenceType.SUBCLAUSE_VARIATION,
        EvidenceType.GLOSSARY_ENTRY,
        EvidenceType.GLOSSARY_ENTRY_VARIATION,
        EvidenceType.TABLE_REFERENCE,
        EvidenceType.TABLE_REFERENCE_VARIATION,
        EvidenceType.TABLE_VARIATION,
        EvidenceType.CALLOUT,
    } == ANSWER_BEARING_EVIDENCE_TYPES


def test_structural_types_are_not_answer_bearing() -> None:
    """Navigation containers should not compete as answer evidence."""
    structural_types = {
        EvidenceType.VOLUME,
        EvidenceType.SECTION,
        EvidenceType.PART,
        EvidenceType.INTRO_PART,
        EvidenceType.SCHEDULE_PART,
        EvidenceType.SPECIFICATION,
        EvidenceType.SPEC_TOPIC,
        EvidenceType.SUBTOPIC,
        EvidenceType.PAGE,
        EvidenceType.GLOSSARY,
    }

    assert not (structural_types & ANSWER_BEARING_EVIDENCE_TYPES)


def test_answer_bearing_type_classification() -> None:
    """Provision records should be included and structure excluded."""
    assert is_answer_bearing_type(EvidenceType.CLAUSE)

    assert is_answer_bearing_type(EvidenceType.SUBCLAUSE)

    assert is_answer_bearing_type(EvidenceType.CALLOUT)

    assert not is_answer_bearing_type(EvidenceType.SECTION)

    assert not is_answer_bearing_type(EvidenceType.SCHEDULE_PART)

    assert not is_answer_bearing_type(EvidenceType.IMAGE_REFERENCE)


def test_selection_removes_structure_and_preserves_order(
    tmp_path: Path,
) -> None:
    """Filtering should retain only eligible records in source order."""
    xml_path = tmp_path / "contents.xml"

    xml_path.write_text(
        _SAMPLE_XML,
        encoding="utf-8",
    )

    records = parse_canonical_records(xml_path)

    selected = select_answer_bearing_records(records)

    assert [record.record_id for record in selected] == [
        "clause-fire",
        "clause-access",
    ]

    assert all(record.record_type in ANSWER_BEARING_EVIDENCE_TYPES for record in selected)
