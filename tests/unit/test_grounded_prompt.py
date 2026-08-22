"""Tests for deterministic grounded NCC prompt construction."""

import pytest

from ncc_grounded_graph_rag.generation.prompt import (
    SYSTEM_PROMPT,
    build_grounded_prompt,
)
from ncc_grounded_graph_rag.schemas.answer import (
    GroundedContextPacket,
    GroundedEvidenceItem,
)
from ncc_grounded_graph_rag.schemas.evidence import (
    EvidenceType,
)
from ncc_grounded_graph_rag.schemas.retrieval import (
    GraphContextOrigin,
)


def make_item(
    evidence_id: str = "E1",
) -> GroundedEvidenceItem:
    """Create grounded evidence for prompt tests."""
    return GroundedEvidenceItem(
        evidence_id=evidence_id,
        record_id="record-a",
        record_type=(EvidenceType.SUBCLAUSE),
        source_order=1,
        sptc="C4D9",
        title=("Openings in fire-isolated exits"),
        citation=("NCC 2025 Volume One > C4D9 2"),
        text=(
            "The automatic-closing operation must be initiated by activation of a smoke detector."
        ),
        origins=[
            GraphContextOrigin(
                source="vector_seed",
                seed_record_id="record-a",
                seed_rank=1,
                seed_score=0.9,
                graph_distance=0,
            )
        ],
    )


def test_prompt_contains_canonical_evidence() -> None:
    """Rendered prompt should contain IDs, citations and source text."""
    context = GroundedContextPacket(
        query=("What initiates automatic closing?"),
        evidence_count=1,
        evidence=[make_item()],
    )

    prompt = build_grounded_prompt(context)

    assert "[E1]" in prompt.user_prompt

    assert "NCC 2025 Volume One > C4D9 2" in prompt.user_prompt

    assert "smoke detector" in prompt.user_prompt


def test_system_prompt_requires_grounding_and_abstention() -> None:
    """Model instructions should prohibit unsupported answers."""
    assert "only from the evidence" in SYSTEM_PROMPT

    assert "evidence is insufficient" in SYSTEM_PROMPT

    assert "[E1]" in SYSTEM_PROMPT


def test_prompt_requires_claim_citations() -> None:
    """User instructions should explicitly require E-number citations."""
    context = GroundedContextPacket(
        query="What is required?",
        evidence_count=1,
        evidence=[make_item()],
    )

    prompt = build_grounded_prompt(context)

    assert "Use [E#] citations" in prompt.user_prompt

    assert "Do not invent NCC provisions" in prompt.user_prompt


def test_non_contiguous_evidence_ids_are_rejected() -> None:
    """Evidence IDs must exactly match deterministic packet order."""
    context = GroundedContextPacket(
        query="What is required?",
        evidence_count=1,
        evidence=[make_item(evidence_id="E2")],
    )

    with pytest.raises(
        ValueError,
        match="contiguous",
    ):
        build_grounded_prompt(context)


def test_empty_evidence_prompt_forces_abstention_path() -> None:
    """Empty retrieval should be represented explicitly to the model."""
    context = GroundedContextPacket(
        query="Unknown question",
        evidence_count=0,
        evidence=[],
    )

    prompt = build_grounded_prompt(context)

    assert "No NCC evidence records were retrieved." in prompt.user_prompt

    assert "evidence is insufficient" in prompt.user_prompt
