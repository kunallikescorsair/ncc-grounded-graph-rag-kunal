"""Human-review evaluation of generated NCC citation faithfulness."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ncc_grounded_graph_rag.evaluation.grounded_qa import (
    GroundedQAEvaluationReport,
)
from ncc_grounded_graph_rag.generation.citations import (
    extract_evidence_ids,
)
from ncc_grounded_graph_rag.schemas.answer import (
    GroundingDecision,
)
from ncc_grounded_graph_rag.schemas.evidence import (
    EvidenceRecord,
    EvidenceType,
)

type CitationFaithfulnessLabel = Literal[
    "supported",
    "partially_supported",
    "unsupported",
    "not_assessable",
]


_SENTENCE_BOUNDARY_PATTERN = re.compile(r"(?<=[.!?])\s+(?=(?:\[E|[A-Z0-9]))")


@dataclass(frozen=True)
class ExtractedCitedClaim:
    """One sentence-like generated claim containing citations."""

    claim_index: int
    claim_text: str
    evidence_ids: tuple[str, ...]


class CitationReviewItem(BaseModel):
    """One human-reviewable generated claim and citation pair."""

    model_config = ConfigDict(frozen=True)

    review_id: str = Field(min_length=1)

    source_report_path: str = Field(min_length=1)

    model_name: str = Field(min_length=1)

    query_id: str = Field(min_length=1)
    query: str = Field(min_length=1)

    decision: GroundingDecision

    claim_index: int = Field(ge=1)
    claim_text: str = Field(min_length=1)

    evidence_id: str = Field(pattern=r"^E[1-9]\d*$")

    record_id: str = Field(min_length=1)

    record_type: EvidenceType

    citation: str = Field(min_length=1)

    evidence_text: str = Field(min_length=1)

    label: CitationFaithfulnessLabel | None = None

    reviewer_notes: str | None = None


class CitationFaithfulnessMetrics(BaseModel):
    """Aggregate metrics from human citation review."""

    model_config = ConfigDict(frozen=True)

    item_count: int = Field(ge=1)

    reviewed_count: int = Field(ge=0)
    unreviewed_count: int = Field(ge=0)

    review_coverage: float = Field(
        ge=0.0,
        le=1.0,
    )

    supported_count: int = Field(ge=0)

    partially_supported_count: int = Field(ge=0)

    unsupported_count: int = Field(ge=0)

    not_assessable_count: int = Field(ge=0)

    assessable_reviewed_count: int = Field(ge=0)

    strict_support_rate: float = Field(
        ge=0.0,
        le=1.0,
    )

    lenient_support_rate: float = Field(
        ge=0.0,
        le=1.0,
    )

    unsupported_rate: float = Field(
        ge=0.0,
        le=1.0,
    )


def extract_cited_claims(
    answer_text: str,
) -> list[ExtractedCitedClaim]:
    """Split an answer into sentence-like units containing citations."""
    normalized_text = answer_text.strip()

    if not normalized_text:
        return []

    segments = [
        segment.strip()
        for segment in (_SENTENCE_BOUNDARY_PATTERN.split(normalized_text))
        if segment.strip()
    ]

    claims: list[ExtractedCitedClaim] = []

    for segment in segments:
        evidence_ids = extract_evidence_ids(segment)

        if not evidence_ids:
            continue

        claims.append(
            ExtractedCitedClaim(
                claim_index=(len(claims) + 1),
                claim_text=segment,
                evidence_ids=tuple(evidence_ids),
            )
        )

    return claims


def build_citation_review_items(
    *,
    report: GroundedQAEvaluationReport,
    records: list[EvidenceRecord],
    source_report_path: str,
) -> list[CitationReviewItem]:
    """Build claim-citation pairs from one grounded-QA report."""
    record_by_id = {record.record_id: record for record in records}

    if len(record_by_id) != len(records):
        raise ValueError("Canonical records contain duplicate record IDs")

    review_items: list[CitationReviewItem] = []

    review_ids: set[str] = set()

    for query_result in report.queries:
        if not (query_result.citation_validation_valid):
            raise ValueError(
                "Citation-faithfulness review "
                "requires structurally valid "
                "citations; query "
                f"{query_result.query_id!r} "
                "contains invalid citations"
            )

        evidence_id_to_record_id = {
            f"E{position}": record_id
            for position, record_id in enumerate(
                query_result.context_record_ids,
                start=1,
            )
        }

        claims = extract_cited_claims(query_result.answer_text)

        for claim in claims:
            for evidence_id in claim.evidence_ids:
                record_id = evidence_id_to_record_id.get(evidence_id)

                if record_id is None:
                    raise ValueError(
                        "Generated citation "
                        f"{evidence_id!r} "
                        "does not map to the "
                        "reported context for "
                        f"{query_result.query_id!r}"
                    )

                record = record_by_id.get(record_id)

                if record is None:
                    raise ValueError(f"Citation maps to unknown canonical record {record_id!r}")

                review_id = f"{query_result.query_id}::claim-{claim.claim_index}::{evidence_id}"

                if review_id in review_ids:
                    raise ValueError(f"Duplicate citation-review ID: {review_id}")

                review_ids.add(review_id)

                review_items.append(
                    CitationReviewItem(
                        review_id=review_id,
                        source_report_path=(source_report_path),
                        model_name=(query_result.model_name),
                        query_id=(query_result.query_id),
                        query=(query_result.query),
                        decision=(query_result.decision),
                        claim_index=(claim.claim_index),
                        claim_text=(claim.claim_text),
                        evidence_id=(evidence_id),
                        record_id=record.record_id,
                        record_type=(record.record_type),
                        citation=(record.citation),
                        evidence_text=(record.text),
                    )
                )

    if not review_items:
        raise ValueError("No cited claims were found in the grounded-QA report")

    return review_items


def write_citation_review_items(
    *,
    items: list[CitationReviewItem],
    path: Path,
    overwrite: bool = False,
) -> None:
    """Write review items as JSON Lines."""
    if not items:
        raise ValueError("Citation review contains no items")

    if path.exists() and not overwrite:
        raise FileExistsError(f"Citation review already exists: {path}")

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    content = "\n".join(item.model_dump_json() for item in items)

    path.write_text(
        content + "\n",
        encoding="utf-8",
    )


def load_citation_review_items(
    path: Path,
) -> list[CitationReviewItem]:
    """Load citation-review JSON Lines."""
    if not path.is_file():
        raise FileNotFoundError(f"Citation review does not exist: {path}")

    items: list[CitationReviewItem] = []

    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        stripped_line = line.strip()

        if not stripped_line:
            continue

        try:
            item = CitationReviewItem.model_validate_json(stripped_line)
        except ValueError as error:
            raise ValueError(f"Invalid citation-review record on line {line_number}") from error

        items.append(item)

    if not items:
        raise ValueError("Citation review is empty")

    review_ids = [item.review_id for item in items]

    if len(review_ids) != len(set(review_ids)):
        raise ValueError("Citation review contains duplicate review IDs")

    return items


def evaluate_citation_reviews(
    items: list[CitationReviewItem],
) -> CitationFaithfulnessMetrics:
    """Calculate metrics from manually labelled citation reviews."""
    if not items:
        raise ValueError("Citation review contains no items")

    reviewed = [item for item in items if item.label is not None]

    supported_count = sum(item.label == "supported" for item in reviewed)

    partially_supported_count = sum(item.label == "partially_supported" for item in reviewed)

    unsupported_count = sum(item.label == "unsupported" for item in reviewed)

    not_assessable_count = sum(item.label == "not_assessable" for item in reviewed)

    assessable_reviewed_count = supported_count + partially_supported_count + unsupported_count

    if assessable_reviewed_count:
        strict_support_rate = supported_count / assessable_reviewed_count

        lenient_support_rate = (
            supported_count + partially_supported_count
        ) / assessable_reviewed_count

        unsupported_rate = unsupported_count / assessable_reviewed_count
    else:
        strict_support_rate = 0.0
        lenient_support_rate = 0.0
        unsupported_rate = 0.0

    item_count = len(items)
    reviewed_count = len(reviewed)

    return CitationFaithfulnessMetrics(
        item_count=item_count,
        reviewed_count=reviewed_count,
        unreviewed_count=(item_count - reviewed_count),
        review_coverage=(reviewed_count / item_count),
        supported_count=(supported_count),
        partially_supported_count=(partially_supported_count),
        unsupported_count=(unsupported_count),
        not_assessable_count=(not_assessable_count),
        assessable_reviewed_count=(assessable_reviewed_count),
        strict_support_rate=(strict_support_rate),
        lenient_support_rate=(lenient_support_rate),
        unsupported_rate=(unsupported_rate),
    )
