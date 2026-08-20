"""Build the deterministic NCC knowledge graph."""

from pathlib import Path

from ncc_grounded_graph_rag.graph.builder import (
    build_ncc_graph,
    write_graph_json,
)
from ncc_grounded_graph_rag.validation.record_integrity import (
    load_canonical_records,
)


def main() -> None:
    """Build and persist the canonical NCC knowledge graph."""
    project_root = Path(__file__).resolve().parents[1]

    canonical_records_path = project_root / "data" / "processed" / "canonical_records.jsonl"

    graph_path = project_root / "artifacts" / "graphs" / "ncc_knowledge_graph.json"

    report_path = project_root / "artifacts" / "reports" / "graph_build_summary.json"

    records = load_canonical_records(canonical_records_path)

    graph, report = build_ncc_graph(records)

    write_graph_json(
        graph=graph,
        report=report,
        output_path=graph_path,
    )

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path.write_text(
        report.model_dump_json(indent=2),
        encoding="utf-8",
    )

    print(
        "Canonical records:",
        f"{report.canonical_record_count:,}",
    )
    print(
        "Evidence nodes:",
        f"{report.evidence_node_count:,}",
    )
    print(
        "Asset nodes:",
        f"{report.asset_node_count:,}",
    )
    print(
        "Total nodes:",
        f"{report.total_node_count:,}",
    )

    print("\nEdges:")
    print(
        "  PARENT_OF:",
        f"{report.parent_of_edge_count:,}",
    )
    print(
        "  CHILD_OF:",
        f"{report.child_of_edge_count:,}",
    )
    print(
        "  REFERENCES (href):",
        f"{report.href_reference_edge_count:,}",
    )
    print(
        "  REFERENCES (explicit):",
        f"{report.explicit_reference_edge_count:,}",
    )
    print(
        "  HAS_ASSET:",
        f"{report.has_asset_edge_count:,}",
    )
    print(
        "  Total:",
        f"{report.total_edge_count:,}",
    )

    print("\nSkipped reference values:")
    print(
        "  External hrefs:",
        f"{report.external_href_values_skipped:,}",
    )
    print(
        "  Non-canonical href targets:",
        f"{report.noncanonical_href_values_skipped:,}",
    )
    print(
        "  Non-canonical explicit targets:",
        f"{report.noncanonical_reference_values_skipped:,}",
    )

    print(f"\nGraph saved to: {graph_path}")
    print(f"Summary saved to: {report_path}")


if __name__ == "__main__":
    main()
