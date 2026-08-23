"""Human-review evaluation of generated claim relevance."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ncc_grounded_graph_rag.evaluation.citation_faithfulness import (
    CitationReviewItem,
)
from ncc_grounded_graph_rag.evaluation.claim_grounding import (
    evaluate_claim_grounding,
)

type ClaimRelevanceLabel = Literal[
    "relevant",
    "partially_relevant",
    "irrelevant",
]


class ClaimRelevanceReviewItem(BaseModel):
    """One generated claim prepared for human relevance review."""

    model_config = ConfigDict(frozen=True)

    review_id: str = Field(min_length=1)

    query_id: str = Field(min_length=1)
    query: str = Field(min_length=1)

    claim_index: int = Field(ge=1)
    claim_text: str = Field(min_length=1)

    grounding_label: str = Field(min_length=1)

    label: ClaimRelevanceLabel | None = None

    reviewer_notes: str | None = None


class ClaimRelevanceMetrics(BaseModel):
    """Aggregate human-reviewed claim relevance metrics."""

    model_config = ConfigDict(frozen=True)

    claim_count: int = Field(ge=1)

    reviewed_count: int = Field(ge=0)
    unreviewed_count: int = Field(ge=0)

    review_coverage: float = Field(
        ge=0.0,
        le=1.0,
    )

    relevant_count: int = Field(ge=0)
    partially_relevant_count: int = Field(ge=0)
    irrelevant_count: int = Field(ge=0)

    relevant_rate: float = Field(
        ge=0.0,
        le=1.0,
    )

    partially_relevant_rate: float = Field(
        ge=0.0,
        le=1.0,
    )

    irrelevant_rate: float = Field(
        ge=0.0,
        le=1.0,
    )

    grounded_and_relevant_count: int = Field(ge=0)

    grounded_and_relevant_rate: float = Field(
        ge=0.0,
        le=1.0,
    )


class ClaimRelevanceReport(BaseModel):
    """Claim-level relevance report."""

    model_config = ConfigDict(frozen=True)

    metrics: ClaimRelevanceMetrics

    claims: list[ClaimRelevanceReviewItem]


def build_claim_relevance_review_items(
    citation_items: list[CitationReviewItem],
) -> list[ClaimRelevanceReviewItem]:
    """Build one relevance-review item per unique generated claim."""
    grounding_report = evaluate_claim_grounding(citation_items)

    items = [
        ClaimRelevanceReviewItem(
            review_id=claim.claim_id,
            query_id=claim.query_id,
            query=claim.query,
            claim_index=claim.claim_index,
            claim_text=claim.claim_text,
            grounding_label=claim.label,
        )
        for claim in grounding_report.claims
    ]

    if not items:
        raise ValueError("No generated claims were found")

    return items


def write_claim_relevance_review_items(
    *,
    items: list[ClaimRelevanceReviewItem],
    path: Path,
    overwrite: bool = False,
) -> None:
    """Write relevance review items as JSON Lines."""
    if not items:
        raise ValueError("Claim relevance review contains no items")

    if path.exists() and not overwrite:
        raise FileExistsError(f"Claim relevance review already exists: {path}")

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    content = "\n".join(item.model_dump_json() for item in items)

    path.write_text(
        content + "\n",
        encoding="utf-8",
    )


def load_claim_relevance_review_items(
    path: Path,
) -> list[ClaimRelevanceReviewItem]:
    """Load claim relevance review JSONL."""
    if not path.is_file():
        raise FileNotFoundError(f"Claim relevance review does not exist: {path}")

    items: list[ClaimRelevanceReviewItem] = []

    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        stripped = line.strip()

        if not stripped:
            continue

        try:
            item = ClaimRelevanceReviewItem.model_validate_json(stripped)
        except ValueError as error:
            raise ValueError(f"Invalid claim relevance record on line {line_number}") from error

        items.append(item)

    if not items:
        raise ValueError("Claim relevance review is empty")

    review_ids = [item.review_id for item in items]

    if len(review_ids) != len(set(review_ids)):
        raise ValueError("Claim relevance review contains duplicate review IDs")

    return items


def evaluate_claim_relevance(
    items: list[ClaimRelevanceReviewItem],
) -> ClaimRelevanceReport:
    """Calculate claim relevance and combined grounding metrics."""
    if not items:
        raise ValueError("Claim relevance review contains no items")

    reviewed = [item for item in items if item.label is not None]

    relevant_count = sum(item.label == "relevant" for item in reviewed)

    partially_relevant_count = sum(item.label == "partially_relevant" for item in reviewed)

    irrelevant_count = sum(item.label == "irrelevant" for item in reviewed)

    grounded_and_relevant_count = sum(
        item.label == "relevant" and item.grounding_label == "supported" for item in reviewed
    )

    claim_count = len(items)
    reviewed_count = len(reviewed)

    if reviewed_count:
        relevant_rate = relevant_count / reviewed_count

        partially_relevant_rate = partially_relevant_count / reviewed_count

        irrelevant_rate = irrelevant_count / reviewed_count

        grounded_and_relevant_rate = grounded_and_relevant_count / reviewed_count
    else:
        relevant_rate = 0.0
        partially_relevant_rate = 0.0
        irrelevant_rate = 0.0
        grounded_and_relevant_rate = 0.0

    metrics = ClaimRelevanceMetrics(
        claim_count=claim_count,
        reviewed_count=reviewed_count,
        unreviewed_count=(claim_count - reviewed_count),
        review_coverage=(reviewed_count / claim_count),
        relevant_count=relevant_count,
        partially_relevant_count=(partially_relevant_count),
        irrelevant_count=irrelevant_count,
        relevant_rate=relevant_rate,
        partially_relevant_rate=(partially_relevant_rate),
        irrelevant_rate=irrelevant_rate,
        grounded_and_relevant_count=(grounded_and_relevant_count),
        grounded_and_relevant_rate=(grounded_and_relevant_rate),
    )

    return ClaimRelevanceReport(
        metrics=metrics,
        claims=items,
    )
