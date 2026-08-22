"""Tests for provider-neutral grounded answer generation."""

import pytest

from ncc_grounded_graph_rag.generation.generator import (
    GroundedAnswerGenerator,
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


class FakeLanguageModel:
    """Deterministic model used by generation tests."""

    def __init__(
        self,
        response: object = ("A grounded answer. [E1]"),
        model_name: str = "fake-model",
    ) -> None:
        self._response = response
        self._model_name = model_name

        self.calls: list[tuple[str, str]] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        self.calls.append(
            (
                system_prompt,
                user_prompt,
            )
        )

        return self._response  # type: ignore[return-value]


def make_context() -> GroundedContextPacket:
    """Create one grounded NCC context."""
    evidence = GroundedEvidenceItem(
        evidence_id="E1",
        record_id="record-1",
        record_type=(EvidenceType.SUBCLAUSE),
        source_order=1,
        sptc="A6G3",
        title="Class 2 buildings",
        citation=("NCC 2025 Volume One > A6G3 1"),
        text=("A Class 2 building is a building containing two or more sole-occupancy units."),
        origins=[
            GraphContextOrigin(
                source="vector_seed",
                seed_record_id="record-1",
                seed_rank=1,
                seed_score=0.95,
                graph_distance=0,
            )
        ],
    )

    return GroundedContextPacket(
        query="What is a Class 2 building?",
        evidence_count=1,
        evidence=[evidence],
    )


def test_generator_returns_model_answer() -> None:
    """Generator should preserve the grounded model response."""
    model = FakeLanguageModel(
        response=("A Class 2 building contains two or more sole-occupancy units. [E1]")
    )

    generator = GroundedAnswerGenerator(model=model)

    result = generator.generate(make_context())

    assert result.answer_text == (
        "A Class 2 building contains two or more sole-occupancy units. [E1]"
    )

    assert result.model_name == "fake-model"


def test_generator_passes_grounded_prompts_to_model() -> None:
    """The language model must receive the grounded prompt."""
    model = FakeLanguageModel()

    generator = GroundedAnswerGenerator(model=model)

    generator.generate(make_context())

    assert len(model.calls) == 1

    system_prompt, user_prompt = model.calls[0]

    assert "only from the evidence" in system_prompt

    assert "What is a Class 2 building?" in user_prompt

    assert "[E1]" in user_prompt

    assert "A6G3 1" in user_prompt


def test_generation_result_preserves_evidence_ids() -> None:
    """Result should expose evidence IDs available to the model."""
    generator = GroundedAnswerGenerator(model=FakeLanguageModel())

    result = generator.generate(make_context())

    assert result.evidence_count == 1

    assert result.evidence_ids == ["E1"]


def test_answer_whitespace_is_trimmed() -> None:
    """Provider formatting whitespace should not leak out."""
    generator = GroundedAnswerGenerator(model=FakeLanguageModel(response=("\n  Answer. [E1]  \n")))

    result = generator.generate(make_context())

    assert result.answer_text == "Answer. [E1]"


def test_empty_model_answer_is_rejected() -> None:
    """A provider must not silently return an empty answer."""
    generator = GroundedAnswerGenerator(model=FakeLanguageModel(response="   "))

    with pytest.raises(
        ValueError,
        match="empty answer",
    ):
        generator.generate(make_context())


def test_non_string_model_answer_is_rejected() -> None:
    """Provider adapters must obey the LanguageModel contract."""
    generator = GroundedAnswerGenerator(model=FakeLanguageModel(response=None))

    with pytest.raises(
        TypeError,
        match="must return a string",
    ):
        generator.generate(make_context())


def test_empty_model_name_is_rejected() -> None:
    """Model identity is required for reproducible evaluation."""
    with pytest.raises(
        ValueError,
        match="name must not be empty",
    ):
        GroundedAnswerGenerator(model=FakeLanguageModel(model_name="   "))
