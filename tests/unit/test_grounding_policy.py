"""Tests for deterministic grounded-answer policy."""

from ncc_grounded_graph_rag.generation.policy import (
    evaluate_grounding_policy,
    is_explicit_abstention,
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


def make_context(
    *,
    empty: bool = False,
) -> GroundedContextPacket:
    """Create grounded evidence for policy tests."""
    if empty:
        return GroundedContextPacket(
            query="What is required?",
            evidence_count=0,
            evidence=[],
        )

    item = GroundedEvidenceItem(
        evidence_id="E1",
        record_id="record-1",
        record_type=EvidenceType.SUBCLAUSE,
        source_order=1,
        sptc="A6G3",
        title="Class 2 buildings",
        citation="NCC 2025 Volume One > A6G3 1",
        text="A Class 2 building contains two or more units.",
        origins=[
            GraphContextOrigin(
                source="vector_seed",
                seed_record_id="record-1",
                seed_rank=1,
                seed_score=0.9,
                graph_distance=0,
            )
        ],
    )

    return GroundedContextPacket(
        query="What is required?",
        evidence_count=1,
        evidence=[item],
    )


def make_generation(
    answer_text: str,
    *,
    empty: bool = False,
) -> GroundedGenerationResult:
    """Create model output matching the requested context."""
    return GroundedGenerationResult(
        query="What is required?",
        model_name="fake-model",
        evidence_count=0 if empty else 1,
        evidence_ids=[] if empty else ["E1"],
        answer_text=answer_text,
    )


def test_valid_cited_answer_is_accepted() -> None:
    """A grounded cited answer should pass policy."""
    report = evaluate_grounding_policy(
        make_generation("A Class 2 building contains two or more units. [E1]"),
        make_context(),
    )

    assert report.decision == "accepted"
    assert report.is_acceptable
    assert not report.is_abstention


def test_unknown_citation_is_blocked() -> None:
    """Unknown E-number citations must block the answer."""
    report = evaluate_grounding_policy(
        make_generation("Unsupported answer. [E999]"),
        make_context(),
    )

    assert report.decision == "blocked"
    assert not report.is_acceptable


def test_malformed_citation_is_blocked() -> None:
    """Malformed citation syntax must block the answer."""
    report = evaluate_grounding_policy(
        make_generation("Unsupported answer. [E0]"),
        make_context(),
    )

    assert report.decision == "blocked"
    assert not report.is_acceptable


def test_uncited_substantive_answer_is_blocked() -> None:
    """NCC claims without citations must not be accepted."""
    report = evaluate_grounding_policy(
        make_generation("A Class 2 building contains two units."),
        make_context(),
    )

    assert report.decision == "blocked"
    assert not report.is_acceptable


def test_explicit_abstention_is_accepted() -> None:
    """The required abstention marker should produce abstention."""
    report = evaluate_grounding_policy(
        make_generation("INSUFFICIENT_EVIDENCE: The supplied records do not answer this."),
        make_context(),
    )

    assert report.decision == "abstained"
    assert report.is_acceptable
    assert report.is_abstention


def test_empty_context_requires_abstention() -> None:
    """No evidence should allow only explicit abstention."""
    report = evaluate_grounding_policy(
        make_generation(
            "INSUFFICIENT_EVIDENCE: No NCC evidence was retrieved.",
            empty=True,
        ),
        make_context(empty=True),
    )

    assert report.decision == "abstained"
    assert report.is_acceptable


def test_empty_context_answer_is_blocked() -> None:
    """A substantive answer with zero evidence must fail."""
    report = evaluate_grounding_policy(
        make_generation(
            "The requirement is X.",
            empty=True,
        ),
        make_context(empty=True),
    )

    assert report.decision == "blocked"
    assert not report.is_acceptable


def test_abstention_marker_is_exact() -> None:
    """Loose wording must not be confused with explicit abstention."""
    assert is_explicit_abstention("INSUFFICIENT_EVIDENCE: Missing class.")

    assert not is_explicit_abstention("The evidence seems insufficient.")


def test_abstention_with_substantive_citations_is_blocked() -> None:
    """Abstention must not be mixed with a cited NCC answer."""
    report = evaluate_grounding_policy(
        make_generation(
            "INSUFFICIENT_EVIDENCE: "
            "The evidence is insufficient. "
            "However, the requirement is X. [E1]"
        ),
        make_context(),
    )

    assert report.decision == "blocked"
    assert not report.is_acceptable
    assert not report.is_abstention

    assert "mixes the abstention marker" in report.reason
