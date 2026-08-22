"""Provider-neutral grounded NCC answer generation."""

from __future__ import annotations

from ncc_grounded_graph_rag.generation.model import (
    LanguageModel,
)
from ncc_grounded_graph_rag.generation.prompt import (
    build_grounded_prompt,
)
from ncc_grounded_graph_rag.schemas.answer import (
    GroundedContextPacket,
    GroundedGenerationResult,
)


class GroundedAnswerGenerator:
    """Generate answers using deterministic NCC grounding."""

    def __init__(
        self,
        model: LanguageModel,
    ) -> None:
        """Connect a language model to the grounding pipeline."""
        model_name = model.model_name.strip()

        if not model_name:
            raise ValueError("Language-model name must not be empty")

        self._model = model

    @property
    def model_name(self) -> str:
        """Return the configured model identifier."""
        return self._model.model_name

    def generate(
        self,
        context: GroundedContextPacket,
    ) -> GroundedGenerationResult:
        """Generate one raw answer from grounded NCC evidence."""
        prompt = build_grounded_prompt(context)

        raw_answer = self._model.generate(
            system_prompt=(prompt.system_prompt),
            user_prompt=(prompt.user_prompt),
        )

        if not isinstance(
            raw_answer,
            str,
        ):
            raise TypeError("Language model must return a string")

        answer_text = raw_answer.strip()

        if not answer_text:
            raise ValueError("Language model returned an empty answer")

        evidence_ids = [evidence.evidence_id for evidence in context.evidence]

        return GroundedGenerationResult(
            query=context.query,
            model_name=(self._model.model_name),
            evidence_count=(context.evidence_count),
            evidence_ids=evidence_ids,
            answer_text=answer_text,
        )
