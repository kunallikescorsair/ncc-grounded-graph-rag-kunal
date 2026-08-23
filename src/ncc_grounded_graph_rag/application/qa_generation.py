"""Adapt grounded generation and policy to the QA application service."""

from __future__ import annotations

from ncc_grounded_graph_rag.application.qa_service import (
    GroundedGenerationOutcome,
    QAStatus,
)
from ncc_grounded_graph_rag.generation.context import (
    build_grounded_context,
)
from ncc_grounded_graph_rag.generation.generator import (
    GroundedAnswerGenerator,
)
from ncc_grounded_graph_rag.generation.model import (
    LanguageModel,
)
from ncc_grounded_graph_rag.generation.policy import (
    evaluate_grounding_policy,
)
from ncc_grounded_graph_rag.schemas.retrieval import (
    GraphContextSearchResponse,
)


class GroundedGenerationAdapter:
    """Run existing generation, citation validation and grounding policy."""

    def __init__(
        self,
        *,
        model: LanguageModel,
    ) -> None:
        """Configure the existing grounded-answer generator."""
        self._generator = GroundedAnswerGenerator(model=model)

    @property
    def model_name(self) -> str:
        """Return the configured language-model identifier."""
        return self._generator.model_name

    def __call__(
        self,
        question: str,
        response: GraphContextSearchResponse,
    ) -> GroundedGenerationOutcome:
        """Generate and policy-check one grounded answer."""
        normalized_question = question.strip()

        if not normalized_question:
            raise ValueError("Question must not be empty")

        if response.query != normalized_question:
            raise ValueError("Graph context query does not match generation question")

        context = build_grounded_context(response)

        if context.query != normalized_question:
            raise ValueError("Grounded context query does not match generation question")

        generation = self._generator.generate(context)

        policy = evaluate_grounding_policy(
            generation,
            context,
        )

        status: QAStatus = policy.decision

        resolved_evidence_ids = [
            citation.evidence_id for citation in policy.citation_validation.citations
        ]

        if status == "abstained":
            resolved_evidence_ids = []

        return GroundedGenerationOutcome(
            model_name=(generation.model_name),
            status=status,
            answer_text=(generation.answer_text),
            cited_evidence_ids=(resolved_evidence_ids),
            policy_reason=policy.reason,
        )
