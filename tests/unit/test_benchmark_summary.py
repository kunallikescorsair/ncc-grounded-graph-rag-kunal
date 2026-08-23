"""Tests for consolidated grounded-QA benchmark reporting."""

from pathlib import Path

import pytest

from ncc_grounded_graph_rag.evaluation.answer_relevance import (
    ClaimRelevanceReviewItem,
)
from ncc_grounded_graph_rag.evaluation.benchmark_summary import (
    BenchmarkSourcePaths,
    build_consolidated_benchmark_report,
    render_benchmark_markdown,
    write_consolidated_benchmark_report,
)
from ncc_grounded_graph_rag.evaluation.citation_faithfulness import (
    CitationFaithfulnessLabel,
    CitationReviewItem,
)
from ncc_grounded_graph_rag.evaluation.grounded_qa import (
    GroundedQAEvaluationConfig,
    GroundedQAEvaluationReport,
    GroundedQAMetrics,
    GroundedQAQueryEvaluation,
)
from ncc_grounded_graph_rag.schemas.evidence import (
    EvidenceType,
)


def make_grounded_report(
    model_name: str = "fake-model",
) -> GroundedQAEvaluationReport:
    """Create one minimal grounded-QA benchmark report."""
    configuration = GroundedQAEvaluationConfig(
        model_name=model_name,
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
        average_support_citation_recall=0.5,
        valid_citation_count=4,
        labelled_citation_count=2,
        labelled_citation_precision=0.5,
        average_retrieval_seconds=0.2,
        average_generation_seconds=1.0,
        average_total_seconds=1.2,
    )

    query = GroundedQAQueryEvaluation(
        query_id="query",
        query="Question?",
        model_name=model_name,
        decision="accepted",
        is_acceptable=True,
        is_abstention=False,
        answer_text="Answer [E1].",
        evidence_count=4,
        context_record_ids=[
            "record-1",
            "record-2",
            "record-3",
            "record-4",
        ],
        cited_evidence_ids=[
            "E1",
        ],
        cited_record_ids=[
            "record-1",
        ],
        invalid_evidence_ids=[],
        malformed_citations=[],
        citation_validation_valid=True,
        primary_context_recall=1.0,
        support_context_recall=1.0,
        primary_citation_recall=1.0,
        support_citation_recall=0.5,
        labelled_citation_precision=0.5,
        retrieval_seconds=0.2,
        generation_seconds=1.0,
        total_seconds=1.2,
    )

    return GroundedQAEvaluationReport(
        golden_set_path="golden.yaml",
        configuration=configuration,
        metrics=metrics,
        queries=[query],
    )


def make_citation_item(
    *,
    review_id: str,
    claim_index: int,
    evidence_id: str,
    label: CitationFaithfulnessLabel,
    claim_text: str,
    model_name: str = "fake-model",
) -> CitationReviewItem:
    """Create one human-reviewed citation pair."""
    return CitationReviewItem(
        review_id=review_id,
        source_report_path="report.json",
        model_name=model_name,
        query_id="query",
        query="Question?",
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


def make_citation_items() -> list[CitationReviewItem]:
    """Create three claims with four reviewed citations."""
    return [
        make_citation_item(
            review_id="query::claim-1::E1",
            claim_index=1,
            evidence_id="E1",
            label="supported",
            claim_text="Supported claim.",
        ),
        make_citation_item(
            review_id="query::claim-1::E2",
            claim_index=1,
            evidence_id="E2",
            label="unsupported",
            claim_text="Supported claim.",
        ),
        make_citation_item(
            review_id="query::claim-2::E3",
            claim_index=2,
            evidence_id="E3",
            label="partially_supported",
            claim_text="Partial claim.",
        ),
        make_citation_item(
            review_id="query::claim-3::E4",
            claim_index=3,
            evidence_id="E4",
            label="unsupported",
            claim_text="Unsupported claim.",
        ),
    ]


def make_relevance_items() -> list[ClaimRelevanceReviewItem]:
    """Create relevance labels matching derived grounding."""
    return [
        ClaimRelevanceReviewItem(
            review_id="query::claim-1",
            query_id="query",
            query="Question?",
            claim_index=1,
            claim_text="Supported claim.",
            grounding_label="supported",
            label="relevant",
        ),
        ClaimRelevanceReviewItem(
            review_id="query::claim-2",
            query_id="query",
            query="Question?",
            claim_index=2,
            claim_text="Partial claim.",
            grounding_label="partially_supported",
            label="partially_relevant",
        ),
        ClaimRelevanceReviewItem(
            review_id="query::claim-3",
            query_id="query",
            query="Question?",
            claim_index=3,
            claim_text="Unsupported claim.",
            grounding_label="unsupported",
            label="irrelevant",
        ),
    ]


def make_sources() -> BenchmarkSourcePaths:
    """Create portable benchmark source paths."""
    return BenchmarkSourcePaths(
        grounded_qa_report="report.json",
        citation_review="citation.jsonl",
        relevance_review="relevance.jsonl",
    )


def test_builds_consolidated_metrics() -> None:
    """All evaluation layers should be consolidated."""
    report = build_consolidated_benchmark_report(
        grounded_report=(make_grounded_report()),
        citation_items=(make_citation_items()),
        relevance_items=(make_relevance_items()),
        sources=make_sources(),
    )

    assert report.model_name == "fake-model"

    assert report.benchmark_query_count == 1

    assert report.grounded_qa.citation_validity_rate == 1.0

    assert report.citation_faithfulness.strict_support_rate == pytest.approx(0.25)

    assert report.citation_faithfulness.lenient_support_rate == pytest.approx(0.5)

    assert report.claim_grounding.directly_supported_claim_rate == pytest.approx(1 / 3)

    assert report.answer_relevance.relevant_rate == pytest.approx(1 / 3)

    assert report.answer_relevance.grounded_and_relevant_rate == pytest.approx(1 / 3)


def test_failure_groups_are_derived() -> None:
    """Failure analysis should surface claim-level issues."""
    report = build_consolidated_benchmark_report(
        grounded_report=(make_grounded_report()),
        citation_items=(make_citation_items()),
        relevance_items=(make_relevance_items()),
        sources=make_sources(),
    )

    failure = report.failure_analysis

    assert failure.unsupported_only_claim_count == 1

    assert failure.partially_supported_only_claim_count == 1

    assert failure.over_cited_claim_count == 1

    assert failure.irrelevant_claim_count == 1

    assert len(failure.observed_qualitative_failure_modes) > 0


def test_model_mismatch_is_rejected() -> None:
    """Citation reviews must belong to the benchmark model."""
    citation_items = make_citation_items()

    citation_items[0] = citation_items[0].model_copy(update={"model_name": "different-model"})

    with pytest.raises(
        ValueError,
        match="model names",
    ):
        build_consolidated_benchmark_report(
            grounded_report=(make_grounded_report()),
            citation_items=citation_items,
            relevance_items=(make_relevance_items()),
            sources=make_sources(),
        )


def test_relevance_grounding_mismatch_is_rejected() -> None:
    """Stored relevance grounding must match derived grounding."""
    relevance_items = make_relevance_items()

    relevance_items[0] = relevance_items[0].model_copy(update={"grounding_label": "unsupported"})

    with pytest.raises(
        ValueError,
        match="grounding label",
    ):
        build_consolidated_benchmark_report(
            grounded_report=(make_grounded_report()),
            citation_items=(make_citation_items()),
            relevance_items=(relevance_items),
            sources=make_sources(),
        )


def test_incomplete_relevance_review_is_rejected() -> None:
    """Final consolidated report requires complete relevance review."""
    relevance_items = make_relevance_items()

    relevance_items[0] = relevance_items[0].model_copy(update={"label": None})

    with pytest.raises(
        ValueError,
        match="complete relevance review",
    ):
        build_consolidated_benchmark_report(
            grounded_report=(make_grounded_report()),
            citation_items=(make_citation_items()),
            relevance_items=(relevance_items),
            sources=make_sources(),
        )


def test_markdown_contains_key_metrics() -> None:
    """Markdown output should expose portfolio-facing metrics."""
    report = build_consolidated_benchmark_report(
        grounded_report=(make_grounded_report()),
        citation_items=(make_citation_items()),
        relevance_items=(make_relevance_items()),
        sources=make_sources(),
    )

    markdown = render_benchmark_markdown(report)

    assert "# Grounded NCC QA Benchmark Summary" in markdown

    assert "Primary context recall" in markdown

    assert "Citation faithfulness" in markdown

    assert "Directly grounded and directly relevant" in markdown

    assert "universal NCC accuracy" in markdown


def test_writes_json_and_markdown(
    tmp_path: Path,
) -> None:
    """Both benchmark artifact formats should be written."""
    report = build_consolidated_benchmark_report(
        grounded_report=(make_grounded_report()),
        citation_items=(make_citation_items()),
        relevance_items=(make_relevance_items()),
        sources=make_sources(),
    )

    json_path = tmp_path / "summary.json"

    markdown_path = tmp_path / "summary.md"

    write_consolidated_benchmark_report(
        report=report,
        json_path=json_path,
        markdown_path=markdown_path,
    )

    assert json_path.is_file()
    assert markdown_path.is_file()

    assert '"model_name": "fake-model"' in json_path.read_text(encoding="utf-8")

    assert "Grounded NCC QA Benchmark Summary" in markdown_path.read_text(encoding="utf-8")
