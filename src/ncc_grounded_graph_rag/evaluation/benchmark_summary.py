"""Consolidated benchmark reporting for grounded NCC QA."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from ncc_grounded_graph_rag.evaluation.answer_relevance import (
    ClaimRelevanceMetrics,
    ClaimRelevanceReviewItem,
    evaluate_claim_relevance,
)
from ncc_grounded_graph_rag.evaluation.citation_faithfulness import (
    CitationFaithfulnessMetrics,
    CitationReviewItem,
    evaluate_citation_reviews,
)
from ncc_grounded_graph_rag.evaluation.claim_grounding import (
    ClaimGroundingMetrics,
    ClaimGroundingReport,
    evaluate_claim_grounding,
)
from ncc_grounded_graph_rag.evaluation.grounded_qa import (
    GroundedQAEvaluationConfig,
    GroundedQAEvaluationReport,
    GroundedQAMetrics,
)

OBSERVED_QUALITATIVE_FAILURE_MODES = [
    "scope_drift_between_similar_provisions",
    "normative_strengthening",
    "omitted_exception_or_qualification",
    "incorrect_cross_reference",
    "distorted_definition",
    "heading_only_citation",
    "irrelevant_over_citation",
    "answer_relevance_drift",
]


class BenchmarkSourcePaths(BaseModel):
    """Input artifacts used to construct the benchmark summary."""

    model_config = ConfigDict(frozen=True)

    grounded_qa_report: str = Field(min_length=1)
    citation_review: str = Field(min_length=1)
    relevance_review: str = Field(min_length=1)


class BenchmarkFailureClaim(BaseModel):
    """One generated claim surfaced by failure analysis."""

    model_config = ConfigDict(frozen=True)

    claim_id: str = Field(min_length=1)

    query_id: str = Field(min_length=1)
    query: str = Field(min_length=1)

    claim_text: str = Field(min_length=1)

    grounding_label: str = Field(min_length=1)

    relevance_label: str | None = None


class BenchmarkFailureAnalysis(BaseModel):
    """Automatically derived benchmark failure groups."""

    model_config = ConfigDict(frozen=True)

    unsupported_only_claim_count: int = Field(ge=0)

    partially_supported_only_claim_count: int = Field(ge=0)

    over_cited_claim_count: int = Field(ge=0)

    irrelevant_claim_count: int = Field(ge=0)

    unsupported_only_claims: list[BenchmarkFailureClaim]

    partially_supported_only_claims: list[BenchmarkFailureClaim]

    over_cited_claims: list[BenchmarkFailureClaim]

    irrelevant_claims: list[BenchmarkFailureClaim]

    observed_qualitative_failure_modes: list[str]


class ConsolidatedBenchmarkReport(BaseModel):
    """Complete reproducible benchmark summary."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.0"

    model_name: str = Field(min_length=1)

    benchmark_query_count: int = Field(ge=1)

    sources: BenchmarkSourcePaths

    configuration: GroundedQAEvaluationConfig

    grounded_qa: GroundedQAMetrics

    citation_faithfulness: CitationFaithfulnessMetrics

    claim_grounding: ClaimGroundingMetrics

    answer_relevance: ClaimRelevanceMetrics

    failure_analysis: BenchmarkFailureAnalysis


def _validate_model_consistency(
    *,
    grounded_report: GroundedQAEvaluationReport,
    citation_items: list[CitationReviewItem],
) -> None:
    """Ensure reviewed citations belong to the benchmark model."""
    expected_model = grounded_report.configuration.model_name

    observed_models = {item.model_name for item in citation_items}

    if observed_models != {expected_model}:
        raise ValueError("Citation review model names do not match the grounded-QA benchmark model")


def _validate_query_consistency(
    *,
    grounded_report: GroundedQAEvaluationReport,
    citation_items: list[CitationReviewItem],
) -> None:
    """Ensure reviewed query IDs exist in the grounded-QA report."""
    report_query_ids = {query.query_id for query in grounded_report.queries}

    review_query_ids = {item.query_id for item in citation_items}

    unknown_query_ids = review_query_ids - report_query_ids

    if unknown_query_ids:
        raise ValueError(
            "Citation review contains query IDs "
            "not present in the grounded-QA report: "
            f"{sorted(unknown_query_ids)}"
        )


def _validate_relevance_grounding(
    *,
    claim_report: ClaimGroundingReport,
    relevance_items: list[ClaimRelevanceReviewItem],
) -> None:
    """Ensure relevance data retains the derived grounding labels."""
    grounding_by_claim_id = {claim.claim_id: claim.label for claim in claim_report.claims}

    relevance_ids = {item.review_id for item in relevance_items}

    grounding_ids = set(grounding_by_claim_id)

    if relevance_ids != grounding_ids:
        raise ValueError("Claim relevance review IDs do not match claim-grounding IDs")

    for item in relevance_items:
        expected_label = grounding_by_claim_id[item.review_id]

        if item.grounding_label != expected_label:
            raise ValueError(
                "Claim relevance grounding label "
                f"does not match derived grounding "
                f"for {item.review_id!r}"
            )


def _make_failure_claim(
    *,
    claim_id: str,
    query_id: str,
    query: str,
    claim_text: str,
    grounding_label: str,
    relevance_label: str | None,
) -> BenchmarkFailureClaim:
    """Create one normalized failure-analysis record."""
    return BenchmarkFailureClaim(
        claim_id=claim_id,
        query_id=query_id,
        query=query,
        claim_text=claim_text,
        grounding_label=grounding_label,
        relevance_label=relevance_label,
    )


def _build_failure_analysis(
    *,
    claim_report: ClaimGroundingReport,
    relevance_items: list[ClaimRelevanceReviewItem],
) -> BenchmarkFailureAnalysis:
    """Build deterministic claim failure groups."""
    relevance_by_claim_id = {item.review_id: item.label for item in relevance_items}

    unsupported_only: list[BenchmarkFailureClaim] = []

    partially_supported_only: list[BenchmarkFailureClaim] = []

    over_cited: list[BenchmarkFailureClaim] = []

    for claim in claim_report.claims:
        failure_claim = _make_failure_claim(
            claim_id=claim.claim_id,
            query_id=claim.query_id,
            query=claim.query,
            claim_text=claim.claim_text,
            grounding_label=claim.label,
            relevance_label=(relevance_by_claim_id[claim.claim_id]),
        )

        if claim.label == "unsupported":
            unsupported_only.append(failure_claim)

        if claim.label == "partially_supported":
            partially_supported_only.append(failure_claim)

        if claim.is_over_cited:
            over_cited.append(failure_claim)

    irrelevant = [
        _make_failure_claim(
            claim_id=item.review_id,
            query_id=item.query_id,
            query=item.query,
            claim_text=item.claim_text,
            grounding_label=(item.grounding_label),
            relevance_label=item.label,
        )
        for item in relevance_items
        if item.label == "irrelevant"
    ]

    return BenchmarkFailureAnalysis(
        unsupported_only_claim_count=len(unsupported_only),
        partially_supported_only_claim_count=(len(partially_supported_only)),
        over_cited_claim_count=len(over_cited),
        irrelevant_claim_count=len(irrelevant),
        unsupported_only_claims=(unsupported_only),
        partially_supported_only_claims=(partially_supported_only),
        over_cited_claims=over_cited,
        irrelevant_claims=irrelevant,
        observed_qualitative_failure_modes=list(OBSERVED_QUALITATIVE_FAILURE_MODES),
    )


def build_consolidated_benchmark_report(
    *,
    grounded_report: GroundedQAEvaluationReport,
    citation_items: list[CitationReviewItem],
    relevance_items: list[ClaimRelevanceReviewItem],
    sources: BenchmarkSourcePaths,
) -> ConsolidatedBenchmarkReport:
    """Combine all grounded-QA evaluation layers."""
    if not citation_items:
        raise ValueError("Citation review contains no items")

    if not relevance_items:
        raise ValueError("Claim relevance review contains no items")

    _validate_model_consistency(
        grounded_report=grounded_report,
        citation_items=citation_items,
    )

    _validate_query_consistency(
        grounded_report=grounded_report,
        citation_items=citation_items,
    )

    citation_metrics = evaluate_citation_reviews(citation_items)

    if citation_metrics.review_coverage != 1.0:
        raise ValueError("Consolidated benchmark requires complete citation review")

    claim_report = evaluate_claim_grounding(citation_items)

    _validate_relevance_grounding(
        claim_report=claim_report,
        relevance_items=relevance_items,
    )

    relevance_report = evaluate_claim_relevance(relevance_items)

    if relevance_report.metrics.review_coverage != 1.0:
        raise ValueError("Consolidated benchmark requires complete relevance review")

    failure_analysis = _build_failure_analysis(
        claim_report=claim_report,
        relevance_items=relevance_items,
    )

    return ConsolidatedBenchmarkReport(
        model_name=(grounded_report.configuration.model_name),
        benchmark_query_count=(grounded_report.metrics.query_count),
        sources=sources,
        configuration=(grounded_report.configuration),
        grounded_qa=(grounded_report.metrics),
        citation_faithfulness=(citation_metrics),
        claim_grounding=(claim_report.metrics),
        answer_relevance=(relevance_report.metrics),
        failure_analysis=(failure_analysis),
    )


def render_benchmark_markdown(
    report: ConsolidatedBenchmarkReport,
) -> str:
    """Render the consolidated benchmark as Markdown."""
    grounded = report.grounded_qa

    citation = report.citation_faithfulness

    claim = report.claim_grounding

    relevance = report.answer_relevance

    failure = report.failure_analysis

    lines = [
        "# Grounded NCC QA Benchmark Summary",
        "",
        f"- Model: `{report.model_name}`",
        (f"- Golden queries: {report.benchmark_query_count}"),
        (f"- BGE seed k: {report.configuration.seed_k}"),
        (f"- Graph context limit: {report.configuration.context_limit}"),
        (f"- Ollama context length: {report.configuration.model_context_length}"),
        (f"- Temperature: {report.configuration.temperature}"),
        (f"- Seed: {report.configuration.seed}"),
        "",
        "## Retrieval",
        "",
        (f"- Primary context recall: {grounded.average_primary_context_recall:.3f}"),
        (f"- Support context recall: {grounded.average_support_context_recall:.3f}"),
        "",
        "## Grounded generation policy",
        "",
        (
            "- Accepted answers: "
            f"{grounded.accepted_count}/"
            f"{grounded.query_count} "
            f"({grounded.accepted_rate:.3f})"
        ),
        (
            "- Abstained answers: "
            f"{grounded.abstained_count}/"
            f"{grounded.query_count} "
            f"({grounded.abstention_rate:.3f})"
        ),
        (
            "- Blocked answers: "
            f"{grounded.blocked_count}/"
            f"{grounded.query_count} "
            f"({grounded.blocked_rate:.3f})"
        ),
        (f"- Citation structural validity: {grounded.citation_validity_rate:.3f}"),
        "",
        "## Citation faithfulness",
        "",
        (f"- Reviewed claim-citation pairs: {citation.reviewed_count}"),
        (f"- Strict support rate: {citation.strict_support_rate:.3f}"),
        (f"- Lenient support rate: {citation.lenient_support_rate:.3f}"),
        (f"- Unsupported citation rate: {citation.unsupported_rate:.3f}"),
        "",
        "## Claim grounding",
        "",
        (f"- Generated cited claims: {claim.claim_count}"),
        (
            "- Directly supported: "
            f"{claim.supported_claim_count}/"
            f"{claim.claim_count} "
            f"({claim.directly_supported_claim_rate:.3f})"
        ),
        (
            "- Partially supported only: "
            f"{claim.partially_supported_claim_count}/"
            f"{claim.claim_count} "
            f"({claim.partially_supported_only_claim_rate:.3f})"
        ),
        (
            "- Unsupported only: "
            f"{claim.unsupported_claim_count}/"
            f"{claim.claim_count} "
            f"({claim.unsupported_only_claim_rate:.3f})"
        ),
        (
            "- Over-cited: "
            f"{claim.over_cited_claim_count}/"
            f"{claim.claim_count} "
            f"({claim.over_cited_claim_rate:.3f})"
        ),
        "",
        "## Answer relevance",
        "",
        (
            "- Relevant: "
            f"{relevance.relevant_count}/"
            f"{relevance.claim_count} "
            f"({relevance.relevant_rate:.3f})"
        ),
        (
            "- Partially relevant: "
            f"{relevance.partially_relevant_count}/"
            f"{relevance.claim_count} "
            f"({relevance.partially_relevant_rate:.3f})"
        ),
        (
            "- Irrelevant: "
            f"{relevance.irrelevant_count}/"
            f"{relevance.claim_count} "
            f"({relevance.irrelevant_rate:.3f})"
        ),
        "",
        "## Combined strict metric",
        "",
        (
            "- Directly grounded and directly relevant: "
            f"{relevance.grounded_and_relevant_count}/"
            f"{relevance.claim_count} "
            f"({relevance.grounded_and_relevant_rate:.3f})"
        ),
        "",
        "## Latency",
        "",
        (f"- Average retrieval: {grounded.average_retrieval_seconds:.3f}s"),
        (f"- Average generation: {grounded.average_generation_seconds:.3f}s"),
        (f"- Average total: {grounded.average_total_seconds:.3f}s"),
        "",
        "## Automatically surfaced failure groups",
        "",
        (f"- Unsupported-only claims: {failure.unsupported_only_claim_count}"),
        (f"- Partially-supported-only claims: {failure.partially_supported_only_claim_count}"),
        (f"- Over-cited claims: {failure.over_cited_claim_count}"),
        (f"- Irrelevant claims: {failure.irrelevant_claim_count}"),
        "",
        "## Qualitative failure modes observed during manual review",
        "",
    ]

    lines.extend(
        f"- `{failure_mode}`" for failure_mode in failure.observed_qualitative_failure_modes
    )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            (
                "The retrieval benchmark achieved complete "
                "primary and support context recall on this "
                "10-query manually labelled benchmark. "
                "The remaining errors are therefore dominated "
                "by generation, evidence selection, citation "
                "scope, over-citation, and answer relevance "
                "rather than failure to retrieve the labelled "
                "evidence."
            ),
            "",
            (
                "Citation structural validity does not imply "
                "semantic citation support. The strict combined "
                "metric requires a generated claim to have at "
                "least one fully supporting reviewed citation "
                "and to be directly relevant to the question."
            ),
            "",
            (
                "These results describe this specific small "
                "manually reviewed benchmark and should not be "
                "interpreted as universal NCC accuracy."
            ),
            "",
        ]
    )

    return "\n".join(lines)


def write_consolidated_benchmark_report(
    *,
    report: ConsolidatedBenchmarkReport,
    json_path: Path,
    markdown_path: Path,
    overwrite: bool = False,
) -> None:
    """Write JSON and Markdown benchmark artifacts."""
    for path in (
        json_path,
        markdown_path,
    ):
        if path.exists() and not overwrite:
            raise FileExistsError(f"Benchmark artifact already exists: {path}")

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

    json_path.write_text(
        report.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )

    markdown_path.write_text(
        render_benchmark_markdown(report),
        encoding="utf-8",
    )
