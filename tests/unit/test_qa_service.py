"""Tests for the grounded NCC QA application service."""

from __future__ import annotations

from collections.abc import Callable, Iterator

import pytest

from ncc_grounded_graph_rag.application.qa_service import (
    GroundedGenerationOutcome,
    NCCQAService,
    QAStatus,
)
from ncc_grounded_graph_rag.schemas.evidence import (
    EvidenceType,
)
from ncc_grounded_graph_rag.schemas.retrieval import (
    GraphContextEvidence,
    GraphContextOrigin,
    GraphContextSearchResponse,
)


def make_origin(
    *,
    record_id: str,
    rank: int,
) -> GraphContextOrigin:
    """Create vector-seed provenance."""
    return GraphContextOrigin(
        source="vector_seed",
        seed_record_id=record_id,
        seed_rank=rank,
        seed_score=1.0,
        graph_distance=0,
    )


def make_search_response(
    query: str = "What is a Class 2 building?",
) -> GraphContextSearchResponse:
    """Create a small graph-context response."""
    first_record_id = "record-1"

    second_record_id = "record-2"

    evidence = [
        GraphContextEvidence(
            record_id=first_record_id,
            record_type=(EvidenceType.SUBCLAUSE),
            source_order=1,
            sptc="A6G3",
            title="Class 2 buildings",
            citation=("NCC 2025 Volume One > A6G3(1)"),
            text=("A Class 2 building is a building containing two or more sole-occupancy units."),
            origins=[
                make_origin(
                    record_id=(first_record_id),
                    rank=1,
                )
            ],
        ),
        GraphContextEvidence(
            record_id=second_record_id,
            record_type=(EvidenceType.CALLOUT),
            source_order=2,
            sptc=None,
            title=None,
            citation=("NCC 2025 Volume One > A6G3 > Callout"),
            text=("A Class 2 building includes more than one dwelling."),
            origins=[
                make_origin(
                    record_id=(second_record_id),
                    rank=2,
                )
            ],
        ),
    ]

    return GraphContextSearchResponse(
        query=query,
        seed_k=2,
        context_limit=5,
        seed_count=2,
        context_count=2,
        evidence=evidence,
    )


def make_generation(
    *,
    status: QAStatus = "accepted",
    cited_evidence_ids: (list[str] | None) = None,
) -> GroundedGenerationOutcome:
    """Create a normalized generation result."""
    if cited_evidence_ids is None:
        cited_evidence_ids = [
            "E1",
        ]

    return GroundedGenerationOutcome(
        model_name="fake-model",
        status=status,
        answer_text=("A Class 2 building contains two or more sole-occupancy units [E1]."),
        cited_evidence_ids=(cited_evidence_ids),
        policy_reason=None,
    )


def make_clock(
    values: list[float],
) -> Callable[[], float]:
    """Return a deterministic monotonic clock."""
    iterator: Iterator[float] = iter(values)

    def clock() -> float:
        return next(iterator)

    return clock


def test_service_returns_grounded_response() -> None:
    """Service should combine retrieval and generation."""
    search_response = make_search_response()

    service = NCCQAService(
        search_function=(lambda _query: search_response),
        generate_function=(lambda _question, _context: make_generation()),
        clock=make_clock([0.0, 0.25, 1.25]),
    )

    result = service.ask("What is a Class 2 building?")

    assert result.status == "accepted"

    assert result.model_name == "fake-model"

    assert result.cited_evidence_ids == ["E1"]

    assert len(result.evidence) == 2

    assert result.evidence[0].evidence_id == "E1"

    assert result.evidence[1].evidence_id == "E2"

    assert result.cited_evidence[0].record_id == "record-1"


def test_question_is_trimmed_before_pipeline() -> None:
    """Whitespace should not leak into retrieval or generation."""
    observed_search: list[str] = []

    observed_generation: list[str] = []

    def search(
        query: str,
    ) -> GraphContextSearchResponse:
        observed_search.append(query)

        return make_search_response(query=query)

    def generate(
        question: str,
        _context: (GraphContextSearchResponse),
    ) -> GroundedGenerationOutcome:
        observed_generation.append(question)

        return make_generation()

    service = NCCQAService(
        search_function=search,
        generate_function=generate,
        clock=make_clock([0.0, 0.1, 0.2]),
    )

    result = service.ask("  What is a Class 2 building?  ")

    assert result.question == ("What is a Class 2 building?")

    assert observed_search == ["What is a Class 2 building?"]

    assert observed_generation == ["What is a Class 2 building?"]


def test_empty_question_is_rejected() -> None:
    """Blank questions should fail before retrieval."""
    service = NCCQAService(
        search_function=lambda query: make_search_response(query=query),
        generate_function=(lambda _question, _context: make_generation()),
    )

    with pytest.raises(
        ValueError,
        match="must not be empty",
    ):
        service.ask("   ")


def test_mismatched_search_query_is_rejected() -> None:
    """Retriever must return evidence for the same question."""
    service = NCCQAService(
        search_function=lambda _query: make_search_response(query="Different question"),
        generate_function=(lambda _question, _context: make_generation()),
        clock=make_clock([0.0, 0.1]),
    )

    with pytest.raises(
        ValueError,
        match="mismatched query",
    ):
        service.ask("What is a Class 2 building?")


def test_unknown_citation_is_rejected() -> None:
    """Generation cannot cite evidence absent from context."""
    search_response = make_search_response()

    service = NCCQAService(
        search_function=(lambda _query: search_response),
        generate_function=(lambda _question, _context: make_generation(cited_evidence_ids=["E99"])),
        clock=make_clock([0.0, 0.1, 0.2]),
    )

    with pytest.raises(
        ValueError,
        match="unknown evidence IDs",
    ):
        service.ask("What is a Class 2 building?")


def test_duplicate_citations_are_rejected() -> None:
    """Service response should expose unique cited evidence."""
    search_response = make_search_response()

    service = NCCQAService(
        search_function=(lambda _query: search_response),
        generate_function=(
            lambda _question, _context: make_generation(
                cited_evidence_ids=[
                    "E1",
                    "E1",
                ]
            )
        ),
        clock=make_clock([0.0, 0.1, 0.2]),
    )

    with pytest.raises(
        ValueError,
        match="duplicate evidence IDs",
    ):
        service.ask("What is a Class 2 building?")


def test_abstention_without_citations_is_allowed() -> None:
    """Grounded abstention should pass through cleanly."""
    search_response = make_search_response()

    generation = GroundedGenerationOutcome(
        model_name="fake-model",
        status="abstained",
        answer_text=("INSUFFICIENT_EVIDENCE: The supplied evidence does not answer the question."),
        cited_evidence_ids=[],
        policy_reason=("insufficient_evidence"),
    )

    service = NCCQAService(
        search_function=(lambda _query: search_response),
        generate_function=(lambda _question, _context: generation),
        clock=make_clock([0.0, 0.1, 0.3]),
    )

    result = service.ask("What is a Class 2 building?")

    assert result.status == "abstained"

    assert result.cited_evidence_ids == []

    assert result.cited_evidence == []


def test_service_records_stage_timings() -> None:
    """Retrieval, generation and total latency should be exposed."""
    search_response = make_search_response()

    service = NCCQAService(
        search_function=(lambda _query: search_response),
        generate_function=(lambda _question, _context: make_generation()),
        clock=make_clock([10.0, 10.4, 12.0]),
    )

    result = service.ask("What is a Class 2 building?")

    assert result.retrieval_seconds == pytest.approx(0.4)

    assert result.generation_seconds == pytest.approx(1.6)

    assert result.total_seconds == pytest.approx(2.0)
