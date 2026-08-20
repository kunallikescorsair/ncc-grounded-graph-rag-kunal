"""Build a deterministic NetworkX graph from canonical NCC records."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import networkx as nx

from ncc_grounded_graph_rag.schemas.evidence import (
    EvidenceRecord,
)
from ncc_grounded_graph_rag.schemas.graph import (
    GraphBuildReport,
    GraphEdgeType,
    GraphNodeKind,
    ReferenceKind,
)

type NCCGraph = nx.MultiDiGraph[
    str,
    dict[str, Any],
    dict[str, Any],
]


def asset_node_id(asset_path: str) -> str:
    """Return the deterministic graph ID for one asset."""
    return f"asset:{asset_path}"


def _evidence_node_attributes(
    record: EvidenceRecord,
) -> dict[str, Any]:
    """Convert one evidence record into graph-node attributes."""
    return {
        "node_kind": GraphNodeKind.EVIDENCE.value,
        "record_type": record.record_type.value,
        "source_id": record.source_id,
        "source_order": record.source_order,
        "source_xpath": record.source_xpath,
        "sptc": record.sptc,
        "number": record.number,
        "title": record.title,
        "state": record.state,
        "building": record.building,
        "climate": record.climate,
        "category": record.category,
        "is_variation": record.is_variation,
        "text": record.text,
        "citation": record.citation,
    }


def _add_evidence_nodes(
    graph: NCCGraph,
    records: list[EvidenceRecord],
) -> None:
    """Add one graph node for every canonical evidence record."""
    for record in records:
        graph.add_node(
            record.record_id,
            **_evidence_node_attributes(record),
        )


def _add_hierarchy_edges(
    graph: NCCGraph,
    records: list[EvidenceRecord],
) -> tuple[int, int]:
    """Add auditable parent and child relationships."""
    parent_of_count = 0
    child_of_count = 0

    for record in records:
        parent_id = record.parent_record_id

        if parent_id is None:
            continue

        if parent_id not in graph:
            raise ValueError(
                f"Canonical record references a missing parent: {record.record_id} -> {parent_id}"
            )

        graph.add_edge(
            parent_id,
            record.record_id,
            key=GraphEdgeType.PARENT_OF.value,
            edge_type=GraphEdgeType.PARENT_OF.value,
        )

        parent_of_count += 1

        graph.add_edge(
            record.record_id,
            parent_id,
            key=GraphEdgeType.CHILD_OF.value,
            edge_type=GraphEdgeType.CHILD_OF.value,
        )

        child_of_count += 1

    return parent_of_count, child_of_count


def _source_id_to_record_id(
    records: list[EvidenceRecord],
) -> dict[str, str]:
    """Build a source-XML-ID to canonical-record-ID lookup."""
    lookup: dict[str, str] = {}

    for record in records:
        if record.source_id is None:
            continue

        if record.source_id in lookup:
            raise ValueError(f"Duplicate canonical source ID: {record.source_id}")

        lookup[record.source_id] = record.record_id

    return lookup


def _add_reference_edges(
    graph: NCCGraph,
    records: list[EvidenceRecord],
) -> tuple[int, int, int, int, int]:
    """Add references whose targets are canonical evidence records."""
    source_lookup = _source_id_to_record_id(records)

    href_edge_count = 0
    explicit_reference_edge_count = 0

    external_href_values_skipped = 0
    noncanonical_href_values_skipped = 0
    noncanonical_reference_values_skipped = 0

    for record in records:
        for href in record.hrefs:
            if not href.startswith("#"):
                external_href_values_skipped += 1
                continue

            target_source_id = href.removeprefix("#")

            target_record_id = source_lookup.get(target_source_id)

            if target_record_id is None:
                noncanonical_href_values_skipped += 1
                continue

            edge_key = (
                f"{GraphEdgeType.REFERENCES.value}:{ReferenceKind.HREF.value}:{target_record_id}"
            )

            graph.add_edge(
                record.record_id,
                target_record_id,
                key=edge_key,
                edge_type=GraphEdgeType.REFERENCES.value,
                reference_kind=ReferenceKind.HREF.value,
                reference_value=href,
                target_source_id=target_source_id,
            )

            href_edge_count += 1

        for reference in record.references:
            target_record_id = source_lookup.get(reference)

            if target_record_id is None:
                noncanonical_reference_values_skipped += 1
                continue

            edge_key = (
                f"{GraphEdgeType.REFERENCES.value}:"
                f"{ReferenceKind.REFERENCE.value}:"
                f"{target_record_id}"
            )

            graph.add_edge(
                record.record_id,
                target_record_id,
                key=edge_key,
                edge_type=GraphEdgeType.REFERENCES.value,
                reference_kind=ReferenceKind.REFERENCE.value,
                reference_value=reference,
                target_source_id=reference,
            )

            explicit_reference_edge_count += 1

    return (
        href_edge_count,
        explicit_reference_edge_count,
        external_href_values_skipped,
        noncanonical_href_values_skipped,
        noncanonical_reference_values_skipped,
    )


def _add_asset_edges(
    graph: NCCGraph,
    records: list[EvidenceRecord],
) -> int:
    """Add asset nodes and evidence-to-asset relationships."""
    edge_count = 0

    for record in records:
        for asset_path in record.asset_paths:
            node_id = asset_node_id(asset_path)

            if node_id not in graph:
                graph.add_node(
                    node_id,
                    node_kind=GraphNodeKind.ASSET.value,
                    asset_path=asset_path,
                    label=Path(asset_path).name,
                )

            edge_key = f"{GraphEdgeType.HAS_ASSET.value}:{asset_path}"

            graph.add_edge(
                record.record_id,
                node_id,
                key=edge_key,
                edge_type=GraphEdgeType.HAS_ASSET.value,
                asset_path=asset_path,
            )

            edge_count += 1

    return edge_count


def build_ncc_graph(
    records: list[EvidenceRecord],
) -> tuple[NCCGraph, GraphBuildReport]:
    """Build the deterministic NCC knowledge graph."""
    graph: NCCGraph = nx.MultiDiGraph(name="NCC 2025 Volume One Knowledge Graph")

    _add_evidence_nodes(
        graph,
        records,
    )

    (
        parent_of_count,
        child_of_count,
    ) = _add_hierarchy_edges(
        graph,
        records,
    )

    (
        href_reference_count,
        explicit_reference_count,
        external_href_values_skipped,
        noncanonical_href_values_skipped,
        noncanonical_reference_values_skipped,
    ) = _add_reference_edges(
        graph,
        records,
    )

    has_asset_count = _add_asset_edges(
        graph,
        records,
    )

    evidence_node_count = sum(
        attributes.get("node_kind") == GraphNodeKind.EVIDENCE.value
        for _, attributes in graph.nodes(data=True)
    )

    asset_node_count = sum(
        attributes.get("node_kind") == GraphNodeKind.ASSET.value
        for _, attributes in graph.nodes(data=True)
    )

    report = GraphBuildReport(
        canonical_record_count=len(records),
        evidence_node_count=evidence_node_count,
        asset_node_count=asset_node_count,
        total_node_count=graph.number_of_nodes(),
        parent_of_edge_count=parent_of_count,
        child_of_edge_count=child_of_count,
        href_reference_edge_count=(href_reference_count),
        explicit_reference_edge_count=(explicit_reference_count),
        has_asset_edge_count=has_asset_count,
        total_edge_count=graph.number_of_edges(),
        external_href_values_skipped=(external_href_values_skipped),
        noncanonical_href_values_skipped=(noncanonical_href_values_skipped),
        noncanonical_reference_values_skipped=(noncanonical_reference_values_skipped),
    )

    return graph, report


def graph_to_dict(
    graph: NCCGraph,
    report: GraphBuildReport,
) -> dict[str, Any]:
    """Convert the graph into deterministic JSON-compatible data."""
    nodes: list[dict[str, Any]] = []

    for node_id, attributes in graph.nodes(data=True):
        nodes.append(
            {
                "id": node_id,
                **attributes,
            }
        )

    nodes.sort(
        key=lambda node: (
            (0 if node.get("node_kind") == GraphNodeKind.EVIDENCE.value else 1),
            node.get("source_order", 10**12),
            str(node["id"]),
        )
    )

    edges: list[dict[str, Any]] = []

    for source, target, key, attributes in graph.edges(
        keys=True,
        data=True,
    ):
        edges.append(
            {
                "source": source,
                "target": target,
                "key": str(key),
                **attributes,
            }
        )

    edges.sort(
        key=lambda edge: (
            str(edge["source"]),
            str(edge["edge_type"]),
            str(edge["target"]),
            str(edge["key"]),
        )
    )

    return {
        "metadata": report.model_dump(mode="json"),
        "nodes": nodes,
        "edges": edges,
    }


def write_graph_json(
    graph: NCCGraph,
    report: GraphBuildReport,
    output_path: Path,
) -> None:
    """Write the deterministic graph as UTF-8 JSON."""
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = graph_to_dict(
        graph,
        report,
    )

    output_path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
