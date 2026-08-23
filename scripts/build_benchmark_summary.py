"""Build the consolidated grounded NCC QA benchmark report."""

from __future__ import annotations

import argparse
from pathlib import Path

from ncc_grounded_graph_rag.evaluation.answer_relevance import (
    load_claim_relevance_review_items,
)
from ncc_grounded_graph_rag.evaluation.benchmark_summary import (
    BenchmarkSourcePaths,
    build_consolidated_benchmark_report,
    write_consolidated_benchmark_report,
)
from ncc_grounded_graph_rag.evaluation.citation_faithfulness import (
    load_citation_review_items,
)
from ncc_grounded_graph_rag.evaluation.grounded_qa import (
    GroundedQAEvaluationReport,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Build a consolidated benchmark report from grounded-QA and human-review artifacts."
        )
    )

    parser.add_argument(
        "--grounded-report",
        type=Path,
        default=Path("artifacts/reports/grounded_qa_evaluation_gemma3_4b.json"),
    )

    parser.add_argument(
        "--citation-review",
        type=Path,
        default=Path("evaluation/reviews/grounded_qa_gemma3_4b_review.jsonl"),
    )

    parser.add_argument(
        "--relevance-review",
        type=Path,
        default=Path("evaluation/reviews/grounded_qa_gemma3_4b_relevance_review.jsonl"),
    )

    parser.add_argument(
        "--json-output",
        type=Path,
        default=Path("artifacts/reports/grounded_qa_benchmark_summary_gemma3_4b.json"),
    )

    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=Path("artifacts/reports/grounded_qa_benchmark_summary_gemma3_4b.md"),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    return parser.parse_args()


def resolve_path(
    *,
    project_root: Path,
    path: Path,
) -> Path:
    """Resolve a project-relative or absolute path."""
    if path.is_absolute():
        return path

    return project_root / path


def relative_source_path(
    *,
    project_root: Path,
    path: Path,
) -> str:
    """Store portable source paths where possible."""
    try:
        return str(path.resolve().relative_to(project_root.resolve()))
    except ValueError:
        return str(path.resolve())


def main() -> None:
    """Build the final benchmark summary artifacts."""
    args = parse_args()

    project_root = Path(__file__).resolve().parents[1]

    grounded_report_path = resolve_path(
        project_root=project_root,
        path=args.grounded_report,
    )

    citation_review_path = resolve_path(
        project_root=project_root,
        path=args.citation_review,
    )

    relevance_review_path = resolve_path(
        project_root=project_root,
        path=args.relevance_review,
    )

    json_output_path = resolve_path(
        project_root=project_root,
        path=args.json_output,
    )

    markdown_output_path = resolve_path(
        project_root=project_root,
        path=args.markdown_output,
    )

    if not grounded_report_path.is_file():
        raise FileNotFoundError(f"Grounded-QA report does not exist: {grounded_report_path}")

    grounded_report = GroundedQAEvaluationReport.model_validate_json(
        grounded_report_path.read_text(encoding="utf-8")
    )

    citation_items = load_citation_review_items(citation_review_path)

    relevance_items = load_claim_relevance_review_items(relevance_review_path)

    sources = BenchmarkSourcePaths(
        grounded_qa_report=(
            relative_source_path(
                project_root=project_root,
                path=grounded_report_path,
            )
        ),
        citation_review=(
            relative_source_path(
                project_root=project_root,
                path=citation_review_path,
            )
        ),
        relevance_review=(
            relative_source_path(
                project_root=project_root,
                path=relevance_review_path,
            )
        ),
    )

    report = build_consolidated_benchmark_report(
        grounded_report=grounded_report,
        citation_items=citation_items,
        relevance_items=relevance_items,
        sources=sources,
    )

    write_consolidated_benchmark_report(
        report=report,
        json_path=json_output_path,
        markdown_path=(markdown_output_path),
        overwrite=args.overwrite,
    )

    grounded = report.grounded_qa
    citation = report.citation_faithfulness
    claim = report.claim_grounding
    relevance = report.answer_relevance

    print("Grounded NCC benchmark summary")
    print()

    print(
        "Model:",
        report.model_name,
    )

    print(
        "Golden queries:",
        report.benchmark_query_count,
    )

    print()

    print("Retrieval")
    print(
        "  Primary context recall:",
        (f"{grounded.average_primary_context_recall:.3f}"),
    )
    print(
        "  Support context recall:",
        (f"{grounded.average_support_context_recall:.3f}"),
    )

    print()
    print("Grounded generation")

    print(
        "  Accepted:",
        (f"{grounded.accepted_count}/{grounded.query_count}"),
    )

    print(
        "  Citation validity:",
        (f"{grounded.citation_validity_rate:.3f}"),
    )

    print()
    print("Citation faithfulness")

    print(
        "  Strict support:",
        (f"{citation.strict_support_rate:.3f}"),
    )

    print(
        "  Lenient support:",
        (f"{citation.lenient_support_rate:.3f}"),
    )

    print(
        "  Unsupported:",
        (f"{citation.unsupported_rate:.3f}"),
    )

    print()
    print("Claim grounding")

    print(
        "  Directly supported:",
        (f"{claim.directly_supported_claim_rate:.3f}"),
    )

    print(
        "  Partial only:",
        (f"{claim.partially_supported_only_claim_rate:.3f}"),
    )

    print(
        "  Unsupported only:",
        (f"{claim.unsupported_only_claim_rate:.3f}"),
    )

    print(
        "  Over-cited:",
        (f"{claim.over_cited_claim_rate:.3f}"),
    )

    print()
    print("Answer relevance")

    print(
        "  Relevant:",
        (f"{relevance.relevant_rate:.3f}"),
    )

    print(
        "  Partially relevant:",
        (f"{relevance.partially_relevant_rate:.3f}"),
    )

    print(
        "  Irrelevant:",
        (f"{relevance.irrelevant_rate:.3f}"),
    )

    print()
    print("Combined")

    print(
        "  Grounded + relevant:",
        (f"{relevance.grounded_and_relevant_rate:.3f}"),
    )

    print()
    print(
        "JSON report:",
        json_output_path,
    )

    print(
        "Markdown report:",
        markdown_output_path,
    )


if __name__ == "__main__":
    main()
