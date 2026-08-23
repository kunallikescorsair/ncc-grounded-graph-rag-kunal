"""Tests for the real grounded-generation application adapter."""

from __future__ import annotations

import pytest

from ncc_grounded_graph_rag.application.qa_generation import (
    GroundedGenerationAdapter,
)
from ncc_grounded_graph_rag.schemas.evidence import (
    EvidenceType,
)
from ncc_grounded_graph_rag.schemas.retrieval import (
    GraphContextEvidence,
    GraphContextOrigin,
    GraphContextSearchResponse,
)


class FakeLanguageModel:
    """Deterministic fake language model."""

    def __init__(
        self,
        answer: str,
    ) -> None:
        self.model_name = "fake-model"
        self.answer = answer

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """Return the configured fake answer."""
        assert system_prompt
        assert user_prompt

        return self.answer


def make_response(
    query: str = "What does FRL mean?",
) -> GraphContextSearchResponse:
    """Create one grounded graph-context result."""
    record_id = "record-1"

    origin = GraphContextOrigin(
        source="vector_seed",
        seed_record_id=record_id,
        seed_rank=1,
        seed_score=1.0,
        graph_distance=0,
    )

    evidence = GraphContextEvidence(
        record_id=record_id,
        record_type=EvidenceType.SUBCLAUSE,
        source_order=1,
        sptc=None,
        title="FRL",
        citation=("NCC 2025 Volume One > Definitions > FRL"),
        text=("FRL means Fire Resistance Level."),
        origins=[origin],
    )

    return GraphContextSearchResponse(
        query=query,
        seed_k=1,
        context_limit=5,
        seed_count=1,
        context_count=1,
        evidence=[evidence],
    )


def test_adapter_accepts_valid_grounded_answer() -> None:
    """Valid cited answers should become accepted outcomes."""
    adapter = GroundedGenerationAdapter(
        model=FakeLanguageModel("FRL means Fire Resistance Level [E1].")
    )

    outcome = adapter(
        "What does FRL mean?",
        make_response(),
    )

    assert outcome.status == "accepted"

    assert outcome.model_name == "fake-model"

    assert outcome.cited_evidence_ids == ["E1"]

    assert outcome.policy_reason is not None


def test_adapter_returns_abstention() -> None:
    """Explicit uncited abstention should pass policy."""
    adapter = GroundedGenerationAdapter(
        model=FakeLanguageModel(
            "INSUFFICIENT_EVIDENCE: The supplied NCC evidence does not answer the question."
        )
    )

    outcome = adapter(
        "What does FRL mean?",
        make_response(),
    )

    assert outcome.status == "abstained"

    assert outcome.cited_evidence_ids == []


def test_adapter_blocks_unknown_citation() -> None:
    """Unknown evidence citations should produce blocked outcomes."""
    adapter = GroundedGenerationAdapter(
        model=FakeLanguageModel("FRL means Fire Resistance Level [E99].")
    )

    outcome = adapter(
        "What does FRL mean?",
        make_response(),
    )

    assert outcome.status == "blocked"

    assert outcome.cited_evidence_ids == []

    assert outcome.policy_reason is not None


def test_adapter_blocks_malformed_citation() -> None:
    """Malformed citation tokens should be blocked."""
    adapter = GroundedGenerationAdapter(
        model=FakeLanguageModel("FRL means Fire Resistance Level [E1,].")
    )

    outcome = adapter(
        "What does FRL mean?",
        make_response(),
    )

    assert outcome.status == "blocked"

    assert outcome.cited_evidence_ids == []


def test_adapter_rejects_query_mismatch() -> None:
    """Generation must use evidence retrieved for the same question."""
    adapter = GroundedGenerationAdapter(model=FakeLanguageModel("Answer [E1]."))

    with pytest.raises(
        ValueError,
        match="does not match",
    ):
        adapter(
            "Different question?",
            make_response(),
        )
