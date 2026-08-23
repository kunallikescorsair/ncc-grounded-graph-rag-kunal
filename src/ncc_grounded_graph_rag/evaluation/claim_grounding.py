"""Claim-level grounding metrics derived from citation reviews."""

from __future__ import annotations

from collections import defaultdict
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ncc_grounded_graph_rag.evaluation.citation_faithfulness import (
    CitationReviewItem,
)

type ClaimGroundingLabel = Literal[
    "supported",
    "partially_supported",
    "unsupported",
    "not_assessable",
]


class ClaimGroundingEvaluation(BaseModel):
    """Grounding result for one generated claim."""

    model_config = ConfigDict(frozen=True)

    claim_id: str = Field(min_length=1)

    query_id: str = Field(min_length=1)
    query: str = Field(min_length=1)

    claim_index: int = Field(ge=1)
    claim_text: str = Field(min_length=1)

    label: ClaimGroundingLabel

    citation_count: int = Field(ge=1)

    supported_citation_count: int = Field(ge=0)

    partially_supported_citation_count: int = Field(ge=0)

    unsupported_citation_count: int = Field(ge=0)

    not_assessable_citation_count: int = Field(ge=0)

    is_over_cited: bool


class ClaimGroundingMetrics(BaseModel):
    """Aggregate claim-level grounding metrics."""

    model_config = ConfigDict(frozen=True)

    claim_count: int = Field(ge=1)

    supported_claim_count: int = Field(ge=0)

    partially_supported_claim_count: int = Field(ge=0)

    unsupported_claim_count: int = Field(ge=0)

    not_assessable_claim_count: int = Field(ge=0)

    over_cited_claim_count: int = Field(ge=0)

    directly_supported_claim_rate: float = Field(
        ge=0.0,
        le=1.0,
    )

    partially_supported_only_claim_rate: float = Field(
        ge=0.0,
        le=1.0,
    )

    unsupported_only_claim_rate: float = Field(
        ge=0.0,
        le=1.0,
    )

    not_assessable_only_claim_rate: float = Field(
        ge=0.0,
        le=1.0,
    )

    over_cited_claim_rate: float = Field(
        ge=0.0,
        le=1.0,
    )


class ClaimGroundingReport(BaseModel):
    """Claim-level report derived from citation reviews."""

    model_config = ConfigDict(frozen=True)

    metrics: ClaimGroundingMetrics

    claims: list[ClaimGroundingEvaluation]


def _validate_claim_group(
    items: list[CitationReviewItem],
) -> None:
    """Ensure citation rows refer to one consistent claim."""
    if not items:
        raise ValueError("Claim group contains no citation items")

    first = items[0]

    for item in items[1:]:
        if item.query_id != first.query_id:
            raise ValueError("Claim group contains inconsistent query IDs")

        if item.query != first.query:
            raise ValueError("Claim group contains inconsistent queries")

        if item.claim_index != first.claim_index:
            raise ValueError("Claim group contains inconsistent claim indexes")

        if item.claim_text != first.claim_text:
            raise ValueError("Claim group contains inconsistent claim text")


def _derive_claim_label(
    items: list[CitationReviewItem],
) -> ClaimGroundingLabel:
    """Derive claim support from its citation-level labels."""
    labels = {item.label for item in items}

    if "supported" in labels:
        return "supported"

    if "partially_supported" in labels:
        return "partially_supported"

    if "unsupported" in labels:
        return "unsupported"

    return "not_assessable"


def evaluate_claim_grounding(
    items: list[CitationReviewItem],
) -> ClaimGroundingReport:
    """Aggregate reviewed citation pairs into claim-level outcomes."""
    if not items:
        raise ValueError("Citation review contains no items")

    unreviewed = [item.review_id for item in items if item.label is None]

    if unreviewed:
        raise ValueError("Claim-level grounding requires all citation review items to be labelled")

    grouped: dict[
        tuple[str, int],
        list[CitationReviewItem],
    ] = defaultdict(list)

    for item in items:
        key = (
            item.query_id,
            item.claim_index,
        )

        grouped[key].append(item)

    claims: list[ClaimGroundingEvaluation] = []

    for group in grouped.values():
        _validate_claim_group(group)

        first = group[0]

        supported_count = sum(item.label == "supported" for item in group)

        partially_supported_count = sum(item.label == "partially_supported" for item in group)

        unsupported_count = sum(item.label == "unsupported" for item in group)

        not_assessable_count = sum(item.label == "not_assessable" for item in group)

        supporting_count = supported_count + partially_supported_count

        is_over_cited = supporting_count > 0 and unsupported_count > 0

        label = _derive_claim_label(group)

        claims.append(
            ClaimGroundingEvaluation(
                claim_id=(f"{first.query_id}::claim-{first.claim_index}"),
                query_id=first.query_id,
                query=first.query,
                claim_index=first.claim_index,
                claim_text=first.claim_text,
                label=label,
                citation_count=len(group),
                supported_citation_count=(supported_count),
                partially_supported_citation_count=(partially_supported_count),
                unsupported_citation_count=(unsupported_count),
                not_assessable_citation_count=(not_assessable_count),
                is_over_cited=is_over_cited,
            )
        )

    claim_count = len(claims)

    supported_claim_count = sum(claim.label == "supported" for claim in claims)

    partially_supported_claim_count = sum(claim.label == "partially_supported" for claim in claims)

    unsupported_claim_count = sum(claim.label == "unsupported" for claim in claims)

    not_assessable_claim_count = sum(claim.label == "not_assessable" for claim in claims)

    over_cited_claim_count = sum(claim.is_over_cited for claim in claims)

    metrics = ClaimGroundingMetrics(
        claim_count=claim_count,
        supported_claim_count=(supported_claim_count),
        partially_supported_claim_count=(partially_supported_claim_count),
        unsupported_claim_count=(unsupported_claim_count),
        not_assessable_claim_count=(not_assessable_claim_count),
        over_cited_claim_count=(over_cited_claim_count),
        directly_supported_claim_rate=(supported_claim_count / claim_count),
        partially_supported_only_claim_rate=(partially_supported_claim_count / claim_count),
        unsupported_only_claim_rate=(unsupported_claim_count / claim_count),
        not_assessable_only_claim_rate=(not_assessable_claim_count / claim_count),
        over_cited_claim_rate=(over_cited_claim_count / claim_count),
    )

    return ClaimGroundingReport(
        metrics=metrics,
        claims=claims,
    )
