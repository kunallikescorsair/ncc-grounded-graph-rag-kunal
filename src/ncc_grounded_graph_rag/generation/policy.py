"""Deterministic grounding and abstention policy."""

from __future__ import annotations

from ncc_grounded_graph_rag.generation.citations import (
    validate_answer_citations,
)
from ncc_grounded_graph_rag.schemas.answer import (
    GroundedContextPacket,
    GroundedGenerationResult,
    GroundingPolicyReport,
)

ABSTENTION_PREFIX = "INSUFFICIENT_EVIDENCE:"


def is_explicit_abstention(
    answer_text: str,
) -> bool:
    """Return whether the model used the required abstention marker."""
    return answer_text.strip().startswith(ABSTENTION_PREFIX)


def evaluate_grounding_policy(
    generation: GroundedGenerationResult,
    context: GroundedContextPacket,
) -> GroundingPolicyReport:
    """Apply deterministic safety rules to one generated answer."""
    validation = validate_answer_citations(
        generation,
        context,
    )

    if not validation.is_valid:
        return GroundingPolicyReport(
            decision="blocked",
            is_acceptable=False,
            is_abstention=False,
            reason=("The answer contains invalid or malformed evidence citations."),
            citation_validation=validation,
        )

    abstention = is_explicit_abstention(generation.answer_text)

    if abstention and validation.citation_count > 0:
        return GroundingPolicyReport(
            decision="blocked",
            is_acceptable=False,
            is_abstention=False,
            reason=("The answer mixes the abstention marker with cited substantive NCC content."),
            citation_validation=validation,
        )

    if context.evidence_count == 0:
        if abstention:
            return GroundingPolicyReport(
                decision="abstained",
                is_acceptable=True,
                is_abstention=True,
                reason=("The model explicitly abstained because no evidence was supplied."),
                citation_validation=validation,
            )

        return GroundingPolicyReport(
            decision="blocked",
            is_acceptable=False,
            is_abstention=False,
            reason=("The model attempted an answer when no NCC evidence was supplied."),
            citation_validation=validation,
        )

    if abstention:
        return GroundingPolicyReport(
            decision="abstained",
            is_acceptable=True,
            is_abstention=True,
            reason=("The model explicitly abstained from making an unsupported NCC answer."),
            citation_validation=validation,
        )

    if validation.citation_count == 0:
        return GroundingPolicyReport(
            decision="blocked",
            is_acceptable=False,
            is_abstention=False,
            reason=("A substantive NCC answer must contain at least one valid evidence citation."),
            citation_validation=validation,
        )

    return GroundingPolicyReport(
        decision="accepted",
        is_acceptable=True,
        is_abstention=False,
        reason=("The answer contains only valid citations to supplied NCC evidence."),
        citation_validation=validation,
    )
