"""Tests for claim-level grounding evaluation."""

import pytest

from ncc_grounded_graph_rag.evaluation.citation_faithfulness import (
    CitationFaithfulnessLabel,
    CitationReviewItem,
)
from ncc_grounded_graph_rag.evaluation.claim_grounding import (
    evaluate_claim_grounding,
)
from ncc_grounded_graph_rag.schemas.evidence import (
    EvidenceType,
)


def make_item(
    *,
    review_id: str,
    claim_index: int,
    evidence_id: str,
    label: CitationFaithfulnessLabel | None,
    claim_text: str = "Generated claim.",
) -> CitationReviewItem:
    """Create one citation-review item."""
    return CitationReviewItem(
        review_id=review_id,
        source_report_path="report.json",
        model_name="fake-model",
        query_id="test_query",
        query="Test question?",
        decision="accepted",
        claim_index=claim_index,
        claim_text=claim_text,
        evidence_id=evidence_id,
        record_id=f"record-{evidence_id}",
        record_type=EvidenceType.SUBCLAUSE,
        citation=f"NCC citation {evidence_id}",
        evidence_text=f"Evidence {evidence_id}.",
        label=label,
    )


def test_supported_citation_makes_claim_supported() -> None:
    """One fully supporting citation should support the claim."""
    items = [
        make_item(
            review_id="r1",
            claim_index=1,
            evidence_id="E1",
            label="supported",
        ),
        make_item(
            review_id="r2",
            claim_index=1,
            evidence_id="E2",
            label="partially_supported",
        ),
    ]

    report = evaluate_claim_grounding(items)

    claim = report.claims[0]

    assert claim.label == "supported"

    assert claim.supported_citation_count == 1

    assert claim.partially_supported_citation_count == 1


def test_partial_only_claim_is_partially_supported() -> None:
    """Partial evidence without full support should remain partial."""
    items = [
        make_item(
            review_id="r1",
            claim_index=1,
            evidence_id="E1",
            label="partially_supported",
        ),
        make_item(
            review_id="r2",
            claim_index=1,
            evidence_id="E2",
            label="partially_supported",
        ),
    ]

    report = evaluate_claim_grounding(items)

    assert report.claims[0].label == "partially_supported"


def test_unsupported_only_claim_is_unsupported() -> None:
    """A claim with only unsupported citations should fail."""
    items = [
        make_item(
            review_id="r1",
            claim_index=1,
            evidence_id="E1",
            label="unsupported",
        ),
        make_item(
            review_id="r2",
            claim_index=1,
            evidence_id="E2",
            label="unsupported",
        ),
    ]

    report = evaluate_claim_grounding(items)

    assert report.claims[0].label == "unsupported"


def test_not_assessable_only_claim_is_not_assessable() -> None:
    """Claims with only non-assessable evidence stay unassessable."""
    items = [
        make_item(
            review_id="r1",
            claim_index=1,
            evidence_id="E1",
            label="not_assessable",
        )
    ]

    report = evaluate_claim_grounding(items)

    assert report.claims[0].label == "not_assessable"


def test_mixed_support_and_unsupported_is_over_cited() -> None:
    """Extra unsupported citations should flag over-citation."""
    items = [
        make_item(
            review_id="r1",
            claim_index=1,
            evidence_id="E1",
            label="supported",
        ),
        make_item(
            review_id="r2",
            claim_index=1,
            evidence_id="E2",
            label="unsupported",
        ),
    ]

    report = evaluate_claim_grounding(items)

    claim = report.claims[0]

    assert claim.label == "supported"
    assert claim.is_over_cited

    assert report.metrics.over_cited_claim_count == 1


def test_claim_metrics_are_aggregated() -> None:
    """Claim outcomes should aggregate independently of citations."""
    items = [
        make_item(
            review_id="r1",
            claim_index=1,
            evidence_id="E1",
            label="supported",
            claim_text="Supported claim.",
        ),
        make_item(
            review_id="r2",
            claim_index=1,
            evidence_id="E2",
            label="unsupported",
            claim_text="Supported claim.",
        ),
        make_item(
            review_id="r3",
            claim_index=2,
            evidence_id="E3",
            label="partially_supported",
            claim_text="Partial claim.",
        ),
        make_item(
            review_id="r4",
            claim_index=3,
            evidence_id="E4",
            label="unsupported",
            claim_text="Unsupported claim.",
        ),
        make_item(
            review_id="r5",
            claim_index=4,
            evidence_id="E5",
            label="not_assessable",
            claim_text="Unassessable claim.",
        ),
    ]

    report = evaluate_claim_grounding(items)

    metrics = report.metrics

    assert metrics.claim_count == 4

    assert metrics.supported_claim_count == 1

    assert metrics.partially_supported_claim_count == 1

    assert metrics.unsupported_claim_count == 1

    assert metrics.not_assessable_claim_count == 1

    assert metrics.over_cited_claim_count == 1

    assert metrics.directly_supported_claim_rate == pytest.approx(0.25)

    assert metrics.partially_supported_only_claim_rate == pytest.approx(0.25)

    assert metrics.unsupported_only_claim_rate == pytest.approx(0.25)

    assert metrics.not_assessable_only_claim_rate == pytest.approx(0.25)

    assert metrics.over_cited_claim_rate == pytest.approx(0.25)


def test_unreviewed_items_are_rejected() -> None:
    """Claim metrics require complete human review."""
    items = [
        make_item(
            review_id="r1",
            claim_index=1,
            evidence_id="E1",
            label=None,
        )
    ]

    with pytest.raises(
        ValueError,
        match="all citation review items",
    ):
        evaluate_claim_grounding(items)
