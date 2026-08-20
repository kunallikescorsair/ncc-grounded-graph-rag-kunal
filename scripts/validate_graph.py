"""Validate the deterministic NCC knowledge graph."""

from pathlib import Path

from ncc_grounded_graph_rag.graph.builder import (
    build_ncc_graph,
)
from ncc_grounded_graph_rag.validation.graph_integrity import (
    validate_graph_integrity,
)
from ncc_grounded_graph_rag.validation.record_integrity import (
    load_canonical_records,
)


def main() -> None:
    """Build and validate the NCC knowledge graph."""
    project_root = Path(__file__).resolve().parents[1]

    canonical_records_path = project_root / "data" / "processed" / "canonical_records.jsonl"

    report_path = project_root / "artifacts" / "reports" / "graph_integrity.json"

    records = load_canonical_records(canonical_records_path)

    graph, _ = build_ncc_graph(records)

    report = validate_graph_integrity(
        graph=graph,
        records=records,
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
        "Graph integrity passed:",
        report.integrity_passed,
    )

    print(
        "Canonical records:",
        f"{report.canonical_record_count:,}",
    )

    print(
        "Graph nodes:",
        f"{report.graph_node_count:,}",
    )

    print(
        "Graph edges:",
        f"{report.graph_edge_count:,}",
    )

    print(
        "Evidence nodes:",
        f"{report.evidence_node_count:,}",
    )

    print(
        "Asset nodes:",
        f"{report.asset_node_count:,}",
    )

    print("\nNode issues:")

    print(
        "  Missing evidence nodes:",
        len(report.missing_evidence_node_ids),
    )

    print(
        "  Unexpected evidence nodes:",
        len(report.unexpected_evidence_node_ids),
    )

    print(
        "  Evidence attribute mismatches:",
        len(report.evidence_attribute_mismatch_ids),
    )

    print(
        "  Missing asset nodes:",
        len(report.missing_asset_node_ids),
    )

    print(
        "  Unexpected asset nodes:",
        len(report.unexpected_asset_node_ids),
    )

    print(
        "  Asset attribute mismatches:",
        len(report.asset_attribute_mismatch_ids),
    )

    print(
        "  Invalid node kinds:",
        len(report.invalid_node_kind_ids),
    )

    print("\nHierarchy issues:")

    print(
        "  Missing PARENT_OF:",
        len(report.missing_parent_of_edges),
    )

    print(
        "  Unexpected PARENT_OF:",
        len(report.unexpected_parent_of_edges),
    )

    print(
        "  Missing CHILD_OF:",
        len(report.missing_child_of_edges),
    )

    print(
        "  Unexpected CHILD_OF:",
        len(report.unexpected_child_of_edges),
    )

    print(
        "  Hierarchy cycle nodes:",
        len(report.hierarchy_cycle_node_ids),
    )

    print("\nReference issues:")

    print(
        "  Missing reference edges:",
        len(report.missing_reference_edges),
    )

    print(
        "  Unexpected reference edges:",
        len(report.unexpected_reference_edges),
    )

    print(
        "  Invalid reference edges:",
        len(report.invalid_reference_edges),
    )

    print("\nAsset-edge issues:")

    print(
        "  Missing HAS_ASSET:",
        len(report.missing_asset_edges),
    )

    print(
        "  Unexpected HAS_ASSET:",
        len(report.unexpected_asset_edges),
    )

    print(
        "  Invalid HAS_ASSET:",
        len(report.invalid_asset_edges),
    )

    print(
        "  Orphan asset nodes:",
        len(report.orphan_asset_node_ids),
    )

    print(
        "  Unknown edge types:",
        len(report.unknown_edge_type_edges),
    )

    print(f"\nReport saved to: {report_path}")

    if not report.integrity_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
