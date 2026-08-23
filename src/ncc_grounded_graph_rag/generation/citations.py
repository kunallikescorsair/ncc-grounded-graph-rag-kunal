"""Parse and validate model-generated NCC evidence citations."""

from __future__ import annotations

import re

from ncc_grounded_graph_rag.schemas.answer import (
    CitationValidationReport,
    GroundedContextPacket,
    GroundedGenerationResult,
    ValidatedEvidenceCitation,
)

_SINGLE_EVIDENCE_ID_PATTERN = re.compile(r"E[1-9]\d*")

_GROUPED_CITATION_CONTENT_PATTERN = re.compile(r"E[1-9]\d*(?:\s*,\s*E[1-9]\d*)*")

_EVIDENCE_LIKE_PATTERN = re.compile(r"\[E[^\]]*\]")


def _extract_ids_from_token(
    token: str,
) -> list[str]:
    """Extract evidence IDs from one valid citation token."""
    content = token[1:-1]

    if not _GROUPED_CITATION_CONTENT_PATTERN.fullmatch(content):
        return []

    return _SINGLE_EVIDENCE_ID_PATTERN.findall(content)


def extract_evidence_ids(
    answer_text: str,
) -> list[str]:
    """Extract valid [E#] citations in first-occurrence order.

    Both canonical adjacent citations such as [E1][E2]
    and grouped citations such as [E1, E2] are accepted.
    """
    seen: set[str] = set()
    evidence_ids: list[str] = []

    for match in _EVIDENCE_LIKE_PATTERN.finditer(answer_text):
        token = match.group(0)

        for evidence_id in _extract_ids_from_token(token):
            if evidence_id in seen:
                continue

            seen.add(evidence_id)

            evidence_ids.append(evidence_id)

    return evidence_ids


def extract_malformed_citations(
    answer_text: str,
) -> list[str]:
    """Return malformed evidence-style citation tokens."""
    malformed: list[str] = []
    seen: set[str] = set()

    for match in _EVIDENCE_LIKE_PATTERN.finditer(answer_text):
        token = match.group(0)

        content = token[1:-1]

        if _GROUPED_CITATION_CONTENT_PATTERN.fullmatch(content):
            continue

        if token in seen:
            continue

        seen.add(token)

        malformed.append(token)

    return malformed


def validate_answer_citations(
    generation: GroundedGenerationResult,
    context: GroundedContextPacket,
) -> CitationValidationReport:
    """Validate model citations against the exact supplied context."""
    if generation.query != context.query:
        raise ValueError("Generation query does not match grounded context query")

    expected_evidence_ids = [evidence.evidence_id for evidence in context.evidence]

    if generation.evidence_count != (context.evidence_count):
        raise ValueError("Generation evidence_count does not match grounded context")

    if generation.evidence_ids != (expected_evidence_ids):
        raise ValueError("Generation evidence IDs do not match grounded context")

    evidence_by_id = {evidence.evidence_id: evidence for evidence in context.evidence}

    cited_evidence_ids = extract_evidence_ids(generation.answer_text)

    malformed_citations = extract_malformed_citations(generation.answer_text)

    invalid_evidence_ids = [
        evidence_id for evidence_id in cited_evidence_ids if evidence_id not in evidence_by_id
    ]

    citations = [
        ValidatedEvidenceCitation(
            evidence_id=evidence_id,
            record_id=(evidence_by_id[evidence_id].record_id),
            citation=(evidence_by_id[evidence_id].citation),
        )
        for evidence_id in cited_evidence_ids
        if evidence_id in evidence_by_id
    ]

    is_valid = not (invalid_evidence_ids or malformed_citations)

    return CitationValidationReport(
        is_valid=is_valid,
        citation_count=len(cited_evidence_ids),
        cited_evidence_ids=(cited_evidence_ids),
        invalid_evidence_ids=(invalid_evidence_ids),
        malformed_citations=(malformed_citations),
        citations=citations,
    )
