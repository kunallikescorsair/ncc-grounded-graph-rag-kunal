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


def make_context() -> GroundedContextPacket:
    """Create two canonical evidence records."""
    evidence = [
        GroundedEvidenceItem(
            evidence_id="E1",
            record_id="record-1",
            record_type=(EvidenceType.SUBCLAUSE),
            source_order=1,
            sptc="A6G3",
            title="Class 2 buildings",
            citation=("NCC 2025 Volume One > A6G3 1"),
            text="First evidence.",
            origins=[
                GraphContextOrigin(
                    source="vector_seed",
                    seed_record_id="record-1",
                    seed_rank=1,
                    seed_score=0.9,
                    graph_distance=0,
                )
            ],
        ),
        GroundedEvidenceItem(
            evidence_id="E2",
            record_id="record-2",
            record_type=(EvidenceType.SUBCLAUSE),
            source_order=2,
            sptc="A6G3",
            title="Class 2 buildings",
            citation=("NCC 2025 Volume One > A6G3 2"),
            text="Second evidence.",
            origins=[
                GraphContextOrigin(
                    source="child",
                    seed_record_id="record-1",
                    seed_rank=1,
                    seed_score=0.9,
                    graph_distance=1,
                )
            ],
        ),
    ]

    return GroundedContextPacket(
        query="What is a Class 2 building?",
        evidence_count=2,
        evidence=evidence,
    )


def make_generation(
    answer_text: str,
) -> GroundedGenerationResult:
    """Create generation output matching the test context."""
    return GroundedGenerationResult(
        query="What is a Class 2 building?",
        model_name="fake-model",
        evidence_count=2,
        evidence_ids=[
            "E1",
            "E2",
        ],
        answer_text=answer_text,
    )


def test_extracts_evidence_ids_in_order() -> None:
    """Citation IDs should preserve first-occurrence order."""
    ids = extract_evidence_ids("First [E2], then [E1], then [E2] again.")

    assert ids == [
        "E2",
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

    assert report.citations[0].citation == "NCC 2025 Volume One > A6G3 1"


def test_unknown_evidence_id_is_invalid() -> None:
    """Model citations outside supplied evidence must fail."""
    report = validate_answer_citations(
        make_generation("Unsupported citation [E999]"),
        make_context(),
    )

    assert not report.is_valid

    assert report.invalid_evidence_ids == ["E999"]

    assert report.citations == []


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


def test_non_evidence_brackets_are_ignored() -> None:
    """Ordinary bracket text is outside the E-number citation grammar."""
    report = validate_answer_citations(
        make_generation("Provision [C4D9] without an evidence citation."),
        make_context(),
    )

    assert report.is_valid
    assert report.citation_count == 0


def test_no_citations_is_not_yet_a_validation_error() -> None:
    """Citation completeness belongs to the later grounding policy."""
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
                "E3",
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
