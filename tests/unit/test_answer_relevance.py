"""Tests for human-reviewed generated-claim relevance."""

from pathlib import Path

import pytest

from ncc_grounded_graph_rag.evaluation.answer_relevance import (
    ClaimRelevanceReviewItem,
    build_claim_relevance_review_items,
    evaluate_claim_relevance,
    load_claim_relevance_review_items,
    write_claim_relevance_review_items,
)
from ncc_grounded_graph_rag.evaluation.citation_faithfulness import (
    CitationFaithfulnessLabel,
    CitationReviewItem,
)
from ncc_grounded_graph_rag.schemas.evidence import (
    EvidenceType,
)


def make_citation_item(
    *,
    review_id: str,
    claim_index: int,
    evidence_id: str,
    label: CitationFaithfulnessLabel,
    claim_text: str,
) -> CitationReviewItem:
    """Create one reviewed citation item."""
    return CitationReviewItem(
        review_id=review_id,
        source_report_path="report.json",
        model_name="fake-model",
        query_id="query",
        query="Question?",
        decision="accepted",
        claim_index=claim_index,
        claim_text=claim_text,
        evidence_id=evidence_id,
        record_id=f"record-{evidence_id}",
        record_type=EvidenceType.SUBCLAUSE,
        citation="NCC citation",
        evidence_text="Evidence text.",
        label=label,
    )


def test_builds_one_relevance_item_per_claim() -> None:
    """Multiple citations should collapse to one claim review."""
    citation_items = [
        make_citation_item(
            review_id="r1",
            claim_index=1,
            evidence_id="E1",
            label="supported",
            claim_text="Claim one.",
        ),
        make_citation_item(
            review_id="r2",
            claim_index=1,
            evidence_id="E2",
            label="unsupported",
            claim_text="Claim one.",
        ),
        make_citation_item(
            review_id="r3",
            claim_index=2,
            evidence_id="E3",
            label="partially_supported",
            claim_text="Claim two.",
        ),
    ]

    items = build_claim_relevance_review_items(citation_items)

    assert len(items) == 2

    assert items[0].grounding_label == "supported"

    assert items[1].grounding_label == "partially_supported"


def test_review_items_round_trip_jsonl(
    tmp_path: Path,
) -> None:
    """Relevance reviews should survive JSONL serialization."""
    item = ClaimRelevanceReviewItem(
        review_id="query::claim-1",
        query_id="query",
        query="Question?",
        claim_index=1,
        claim_text="Claim.",
        grounding_label="supported",
        label="relevant",
        reviewer_notes="Directly answers question.",
    )

    path = tmp_path / "relevance.jsonl"

    write_claim_relevance_review_items(
        items=[item],
        path=path,
    )

    loaded = load_claim_relevance_review_items(path)

    assert loaded == [item]


def test_relevance_metrics() -> None:
    """Human relevance labels should aggregate correctly."""
    items = [
        ClaimRelevanceReviewItem(
            review_id="r1",
            query_id="query",
            query="Question?",
            claim_index=1,
            claim_text="Claim 1.",
            grounding_label="supported",
            label="relevant",
        ),
        ClaimRelevanceReviewItem(
            review_id="r2",
            query_id="query",
            query="Question?",
            claim_index=2,
            claim_text="Claim 2.",
            grounding_label="supported",
            label="partially_relevant",
        ),
        ClaimRelevanceReviewItem(
            review_id="r3",
            query_id="query",
            query="Question?",
            claim_index=3,
            claim_text="Claim 3.",
            grounding_label="unsupported",
            label="irrelevant",
        ),
    ]

    report = evaluate_claim_relevance(items)

    metrics = report.metrics

    assert metrics.claim_count == 3
    assert metrics.reviewed_count == 3
    assert metrics.unreviewed_count == 0

    assert metrics.relevant_count == 1

    assert metrics.partially_relevant_count == 1

    assert metrics.irrelevant_count == 1

    assert metrics.relevant_rate == pytest.approx(1 / 3)

    assert metrics.partially_relevant_rate == pytest.approx(1 / 3)

    assert metrics.irrelevant_rate == pytest.approx(1 / 3)

    assert metrics.grounded_and_relevant_count == 1

    assert metrics.grounded_and_relevant_rate == pytest.approx(1 / 3)


def test_unreviewed_items_are_allowed() -> None:
    """Relevance metrics should track incomplete human review."""
    items = [
        ClaimRelevanceReviewItem(
            review_id="r1",
            query_id="query",
            query="Question?",
            claim_index=1,
            claim_text="Claim 1.",
            grounding_label="supported",
            label="relevant",
        ),
        ClaimRelevanceReviewItem(
            review_id="r2",
            query_id="query",
            query="Question?",
            claim_index=2,
            claim_text="Claim 2.",
            grounding_label="supported",
            label=None,
        ),
    ]

    report = evaluate_claim_relevance(items)

    assert report.metrics.reviewed_count == 1

    assert report.metrics.unreviewed_count == 1

    assert report.metrics.review_coverage == 0.5


def test_empty_review_is_rejected() -> None:
    """Empty review datasets should fail explicitly."""
    with pytest.raises(
        ValueError,
        match="contains no items",
    ):
        evaluate_claim_relevance([])
