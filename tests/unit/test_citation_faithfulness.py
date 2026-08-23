"""Tests for human citation-faithfulness evaluation."""

from pathlib import Path

import pytest

from ncc_grounded_graph_rag.evaluation.citation_faithfulness import (
    CitationFaithfulnessLabel,
    CitationReviewItem,
    build_citation_review_items,
    evaluate_citation_reviews,
    extract_cited_claims,
    load_citation_review_items,
    write_citation_review_items,
)
from ncc_grounded_graph_rag.evaluation.grounded_qa import (
    GroundedQAEvaluationConfig,
    GroundedQAEvaluationReport,
    GroundedQAMetrics,
    GroundedQAQueryEvaluation,
)
from ncc_grounded_graph_rag.schemas.evidence import (
    EvidenceRecord,
    EvidenceType,
)


def make_record(
    record_id: str,
    text: str,
) -> EvidenceRecord:
    """Create one canonical NCC record."""
    return EvidenceRecord(
        record_id=record_id,
        record_type=(EvidenceType.SUBCLAUSE),
        xml_tag="subclause",
        source_order=1,
        source_xpath=(f"/test/{record_id}"),
        text=text,
        citation=(f"NCC citation {record_id}"),
        citation_path=[],
        attributes={},
        hrefs=[],
        references=[],
        asset_paths=[],
    )


def make_report() -> GroundedQAEvaluationReport:
    """Create one grounded-QA report."""
    configuration = GroundedQAEvaluationConfig(
        model_name="fake-model",
        seed_k=5,
        context_limit=20,
        max_output_tokens=500,
        model_context_length=8192,
        temperature=0.0,
        seed=42,
    )

    metrics = GroundedQAMetrics(
        query_count=1,
        accepted_count=1,
        abstained_count=0,
        blocked_count=0,
        accepted_rate=1.0,
        abstention_rate=0.0,
        blocked_rate=0.0,
        citation_valid_count=1,
        citation_validity_rate=1.0,
        average_primary_context_recall=1.0,
        average_support_context_recall=1.0,
        average_primary_citation_recall=1.0,
        average_support_citation_recall=0.0,
        valid_citation_count=2,
        labelled_citation_count=1,
        labelled_citation_precision=0.5,
        average_retrieval_seconds=0.1,
        average_generation_seconds=1.0,
        average_total_seconds=1.1,
    )

    query = GroundedQAQueryEvaluation(
        query_id="test_query",
        query="What is required?",
        model_name="fake-model",
        decision="accepted",
        is_acceptable=True,
        is_abstention=False,
        answer_text=("First requirement [E1]. Second requirement [E3]."),
        evidence_count=3,
        context_record_ids=[
            "record-1",
            "record-2",
            "record-3",
        ],
        cited_evidence_ids=[
            "E1",
            "E3",
        ],
        cited_record_ids=[
            "record-1",
            "record-3",
        ],
        invalid_evidence_ids=[],
        malformed_citations=[],
        citation_validation_valid=True,
        primary_context_recall=1.0,
        support_context_recall=1.0,
        primary_citation_recall=1.0,
        support_citation_recall=0.0,
        labelled_citation_precision=0.5,
        retrieval_seconds=0.1,
        generation_seconds=1.0,
        total_seconds=1.1,
    )

    return GroundedQAEvaluationReport(
        golden_set_path="golden.yaml",
        configuration=configuration,
        metrics=metrics,
        queries=[query],
    )


def test_extracts_cited_claims() -> None:
    """Sentence-like claims with citations should be extracted."""
    claims = extract_cited_claims("First claim [E1]. Second claim [E2][E3]. No citation here.")

    assert len(claims) == 2

    assert claims[0].claim_text == "First claim [E1]."

    assert claims[0].evidence_ids == ("E1",)

    assert claims[1].evidence_ids == (
        "E2",
        "E3",
    )


def test_extracts_grouped_citations() -> None:
    """Grouped citations should also create citation pairs."""
    claims = extract_cited_claims("Requirement [E1, E2].")

    assert len(claims) == 1

    assert claims[0].evidence_ids == (
        "E1",
        "E2",
    )


def test_builds_review_items_from_context_order() -> None:
    """E-number IDs should map through context ordering."""
    records = [
        make_record(
            "record-1",
            "Primary evidence.",
        ),
        make_record(
            "record-2",
            "Unused evidence.",
        ),
        make_record(
            "record-3",
            "Supporting evidence.",
        ),
    ]

    items = build_citation_review_items(
        report=make_report(),
        records=records,
        source_report_path="report.json",
    )

    assert len(items) == 2

    assert items[0].evidence_id == "E1"

    assert items[0].record_id == "record-1"

    assert items[0].evidence_text == "Primary evidence."

    assert items[1].evidence_id == "E3"

    assert items[1].record_id == "record-3"


def test_unknown_canonical_record_is_rejected() -> None:
    """Every reported context record must resolve canonically."""
    records = [
        make_record(
            "record-1",
            "Primary evidence.",
        )
    ]

    with pytest.raises(
        ValueError,
        match="unknown canonical record",
    ):
        build_citation_review_items(
            report=make_report(),
            records=records,
            source_report_path=("report.json"),
        )


def test_review_items_round_trip_jsonl(
    tmp_path: Path,
) -> None:
    """Human review data should survive JSONL serialization."""
    item = CitationReviewItem(
        review_id=("query::claim-1::E1"),
        source_report_path="report.json",
        model_name="fake-model",
        query_id="query",
        query="Question?",
        decision="accepted",
        claim_index=1,
        claim_text="Claim [E1].",
        evidence_id="E1",
        record_id="record-1",
        record_type=(EvidenceType.SUBCLAUSE),
        citation="NCC citation",
        evidence_text="Evidence text.",
        label="supported",
        reviewer_notes=("Direct textual support."),
    )

    path = tmp_path / "review.jsonl"

    write_citation_review_items(
        items=[item],
        path=path,
    )

    loaded = load_citation_review_items(path)

    assert loaded == [item]


def test_faithfulness_metrics() -> None:
    """Human labels should produce strict and lenient metrics."""

    def make_item(
        *,
        review_id: str,
        evidence_id: str,
        record_id: str,
        label: CitationFaithfulnessLabel | None,
    ) -> CitationReviewItem:
        return CitationReviewItem(
            review_id=review_id,
            source_report_path="report.json",
            model_name="fake-model",
            query_id="query",
            query="Question?",
            decision="accepted",
            claim_index=1,
            claim_text="Claim [E1].",
            evidence_id=evidence_id,
            record_id=record_id,
            record_type=EvidenceType.SUBCLAUSE,
            citation="NCC citation",
            evidence_text="Evidence text.",
            label=label,
        )

    items = [
        make_item(
            review_id="r1",
            evidence_id="E1",
            record_id="record-1",
            label="supported",
        ),
        make_item(
            review_id="r2",
            evidence_id="E2",
            record_id="record-2",
            label="partially_supported",
        ),
        make_item(
            review_id="r3",
            evidence_id="E3",
            record_id="record-3",
            label="unsupported",
        ),
        make_item(
            review_id="r4",
            evidence_id="E4",
            record_id="record-4",
            label="not_assessable",
        ),
        make_item(
            review_id="r5",
            evidence_id="E5",
            record_id="record-5",
            label=None,
        ),
    ]

    metrics = evaluate_citation_reviews(items)

    assert metrics.item_count == 5
    assert metrics.reviewed_count == 4
    assert metrics.unreviewed_count == 1

    assert metrics.review_coverage == 0.8

    assert metrics.assessable_reviewed_count == 3

    assert metrics.strict_support_rate == pytest.approx(1 / 3)

    assert metrics.lenient_support_rate == pytest.approx(2 / 3)

    assert metrics.unsupported_rate == pytest.approx(1 / 3)
