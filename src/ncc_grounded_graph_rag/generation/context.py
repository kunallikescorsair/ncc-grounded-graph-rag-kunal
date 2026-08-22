"""Deterministic packaging of retrieved NCC evidence."""

from __future__ import annotations

from ncc_grounded_graph_rag.schemas.answer import (
    GroundedContextPacket,
    GroundedEvidenceItem,
)
from ncc_grounded_graph_rag.schemas.retrieval import (
    GraphContextSearchResponse,
)


def build_grounded_context(
    response: GraphContextSearchResponse,
) -> GroundedContextPacket:
    """Convert graph retrieval output into stable [E#] evidence."""
    if not response.query.strip():
        raise ValueError("Graph-context query must not be empty")

    if response.context_count != len(response.evidence):
        raise ValueError("Graph-context context_count does not match evidence length")

    record_ids = [evidence.record_id for evidence in response.evidence]

    if len(record_ids) != len(set(record_ids)):
        raise ValueError("Graph-context response contains duplicate evidence records")

    grounded_evidence = [
        GroundedEvidenceItem(
            evidence_id=f"E{position}",
            record_id=(evidence.record_id),
            record_type=(evidence.record_type),
            source_order=(evidence.source_order),
            sptc=evidence.sptc,
            title=evidence.title,
            citation=(evidence.citation),
            text=evidence.text,
            origins=evidence.origins,
        )
        for position, evidence in enumerate(
            response.evidence,
            start=1,
        )
    ]

    return GroundedContextPacket(
        query=response.query,
        evidence_count=len(grounded_evidence),
        evidence=grounded_evidence,
    )
