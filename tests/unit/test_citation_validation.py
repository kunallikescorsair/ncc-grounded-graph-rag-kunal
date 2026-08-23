"""Tests for grounded NCC citation parsing and validation."""

import pytest

from ncc_grounded_graph_rag.generation.citations import (
    extract_evidence_ids,
    extract_malformed_citations,
    validate_answer_citations,
)
from ncc_grounded_graph_rag.schemas.answer import (
    GroundedContextPacket,
    GroundedEvidenceItem,
    GroundedGenerationResult,
)
from ncc_grounded_graph_rag.schemas.evidence import (
    EvidenceType,
)
from ncc_grounded_graph_rag.schemas.retrieval import (
    GraphContextOrigin,
)


def make_evidence(
    evidence_id: str,
    record_id: str,
    source_order: int,
) -> GroundedEvidenceItem:
    """Create one grounded evidence record."""
    return GroundedEvidenceItem(
        evidence_id=evidence_id,
        record_id=record_id,
        record_type=(EvidenceType.SUBCLAUSE),
        source_order=source_order,
        sptc="A6G3",
        title="Class 2 buildings",
        citation=(f"NCC 2025 Volume One > A6G3 {source_order}"),
        text=(f"Evidence text for {evidence_id}."),
        origins=[
            GraphContextOrigin(
                source="vector_seed",
                seed_record_id=record_id,
                seed_rank=source_order,
                seed_score=0.9,
                graph_distance=0,
            )
        ],
    )


def make_context() -> GroundedContextPacket:
    """Create three canonical evidence records."""
    evidence = [
        make_evidence(
            "E1",
            "record-1",
            1,
        ),
        make_evidence(
            "E2",
            "record-2",
            2,
        ),
        make_evidence(
            "E3",
            "record-3",
            3,
        ),
    ]

    return GroundedContextPacket(
        query="What is a Class 2 building?",
        evidence_count=3,
        evidence=evidence,
    )


def make_generation(
    answer_text: str,
) -> GroundedGenerationResult:
    """Create generation output matching the test context."""
    return GroundedGenerationResult(
        query="What is a Class 2 building?",
        model_name="fake-model",
        evidence_count=3,
        evidence_ids=[
            "E1",
            "E2",
            "E3",
        ],
        answer_text=answer_text,
    )


def test_extracts_adjacent_evidence_ids_in_order() -> None:
    """Canonical adjacent citations should preserve order."""
    ids = extract_evidence_ids("First [E2], then [E1], then [E2] again.")

    assert ids == [
        "E2",
        "E1",
    ]


def test_extracts_grouped_evidence_ids() -> None:
    """Comma-separated evidence IDs should be accepted."""
    ids = extract_evidence_ids("Supported by [E1, E2, E3].")

    assert ids == [
        "E1",
        "E2",
        "E3",
    ]


def test_grouped_and_adjacent_citations_preserve_order() -> None:
    """Mixed citation styles should preserve first-occurrence order."""
    ids = extract_evidence_ids("First [E2, E3], then [E1], then [E3] again.")

    assert ids == [
        "E2",
        "E3",
        "E1",
    ]


def test_valid_citations_resolve_to_canonical_records() -> None:
    """Known E-number citations should map back to NCC evidence."""
    report = validate_answer_citations(
        make_generation("Answer [E1][E2]"),
        make_context(),
    )

    assert report.is_valid

    assert report.invalid_evidence_ids == []

    assert [citation.record_id for citation in report.citations] == [
        "record-1",
        "record-2",
    ]

    assert report.citations[0].citation == ("NCC 2025 Volume One > A6G3 1")


def test_grouped_citations_resolve_to_canonical_records() -> None:
    """Grouped citations should resolve exactly like adjacent citations."""
    report = validate_answer_citations(
        make_generation("Answer [E1, E2, E3]."),
        make_context(),
    )

    assert report.is_valid

    assert report.cited_evidence_ids == [
        "E1",
        "E2",
        "E3",
    ]

    assert [citation.record_id for citation in report.citations] == [
        "record-1",
        "record-2",
        "record-3",
    ]


def test_unknown_evidence_id_is_invalid() -> None:
    """Model citations outside supplied evidence must fail."""
    report = validate_answer_citations(
        make_generation("Unsupported citation [E999]"),
        make_context(),
    )

    assert not report.is_valid

    assert report.invalid_evidence_ids == ["E999"]

    assert report.citations == []


def test_unknown_id_inside_group_is_invalid() -> None:
    """Unknown IDs inside grouped citations must still fail."""
    report = validate_answer_citations(
        make_generation("Partially valid [E1, E999]."),
        make_context(),
    )

    assert not report.is_valid

    assert report.cited_evidence_ids == [
        "E1",
        "E999",
    ]

    assert report.invalid_evidence_ids == ["E999"]

    assert len(report.citations) == 1

    assert report.citations[0].record_id == "record-1"


def test_valid_and_invalid_citations_are_separated() -> None:
    """Valid citations should still resolve when another is invalid."""
    report = validate_answer_citations(
        make_generation("Supported [E1], unsupported [E999]."),
        make_context(),
    )

    assert not report.is_valid

    assert report.cited_evidence_ids == [
        "E1",
        "E999",
    ]

    assert report.invalid_evidence_ids == ["E999"]

    assert len(report.citations) == 1

    assert report.citations[0].record_id == "record-1"


def test_malformed_evidence_citation_is_detected() -> None:
    """Malformed E-style references must not be silently accepted."""
    malformed = extract_malformed_citations("Bad [E0], [E01] and [E].")

    assert malformed == [
        "[E0]",
        "[E01]",
        "[E]",
    ]

    report = validate_answer_citations(
        make_generation("Bad citation [E0]."),
        make_context(),
    )

    assert not report.is_valid

    assert report.malformed_citations == ["[E0]"]


def test_malformed_grouped_citation_is_detected() -> None:
    """Invalid members should make the grouped token malformed."""
    malformed = extract_malformed_citations("Bad [E1, X], [E1, E0] and [E1 E2].")

    assert malformed == [
        "[E1, X]",
        "[E1, E0]",
        "[E1 E2]",
    ]


def test_valid_grouped_citation_is_not_malformed() -> None:
    """Comma-separated valid evidence IDs are supported."""
    malformed = extract_malformed_citations("Supported [E1, E2, E3].")

    assert malformed == []


def test_non_evidence_brackets_are_ignored() -> None:
    """Ordinary bracket text is outside the evidence grammar."""
    report = validate_answer_citations(
        make_generation("Provision [C4D9] without an evidence citation."),
        make_context(),
    )

    assert report.is_valid
    assert report.citation_count == 0


def test_no_citations_is_not_yet_a_validation_error() -> None:
    """Citation completeness belongs to grounding policy."""
    report = validate_answer_citations(
        make_generation("The supplied evidence is insufficient."),
        make_context(),
    )

    assert report.is_valid
    assert report.citation_count == 0

    assert report.cited_evidence_ids == []


def test_mismatched_generation_context_is_rejected() -> None:
    """A generation result cannot be validated against another packet."""
    generation = make_generation("Answer [E1]")

    generation = generation.model_copy(update={"query": "Different question"})

    with pytest.raises(
        ValueError,
        match="query does not match",
    ):
        validate_answer_citations(
            generation,
            make_context(),
        )


def test_mismatched_evidence_ids_are_rejected() -> None:
    """Generation metadata must identify the exact supplied packet."""
    generation = make_generation("Answer [E1]")

    generation = generation.model_copy(
        update={
            "evidence_ids": [
                "E1",
                "E2",
                "E4",
            ]
        }
    )

    with pytest.raises(
        ValueError,
        match="evidence IDs",
    ):
        validate_answer_citations(
            generation,
            make_context(),
        )
