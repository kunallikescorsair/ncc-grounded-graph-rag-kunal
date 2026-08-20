"""Validate the deterministic NCC knowledge graph."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from ncc_grounded_graph_rag.graph.builder import (
    NCCGraph,
    asset_node_id,
)
from ncc_grounded_graph_rag.schemas.evidence import (
    EvidenceRecord,
)
from ncc_grounded_graph_rag.schemas.graph import (
    GraphEdgeType,
    GraphNodeKind,
    ReferenceKind,
)
from ncc_grounded_graph_rag.schemas.graph_integrity import (
    GraphEdgeIssue,
    GraphEdgePair,
    GraphIntegrityReport,
    GraphReferenceEdge,
)


def _evidence_attributes(
    record: EvidenceRecord,
) -> dict[str, Any]:
    """Return graph attributes expected for one evidence record."""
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


def _edge_pairs(
    pairs: set[tuple[str, str]],
) -> list[GraphEdgePair]:
    """Convert relationship pairs into deterministic report models."""
    return [
        GraphEdgePair(
            source=source,
            target=target,
        )
        for source, target in sorted(pairs)
    ]


def _reference_edges(
    relationships: set[tuple[str, str, str]],
) -> list[GraphReferenceEdge]:
    """Convert reference tuples into deterministic report models."""
    return [
        GraphReferenceEdge(
            source=source,
            target=target,
            reference_kind=reference_kind,
        )
        for source, target, reference_kind in sorted(relationships)
    ]


def _cycle_nodes(
    evidence_node_ids: set[str],
    parent_of_pairs: set[tuple[str, str]],
) -> list[str]:
    """Detect nodes participating in PARENT_OF hierarchy cycles."""
    children: dict[str, set[str]] = defaultdict(set)

    indegree = {node_id: 0 for node_id in evidence_node_ids}

    for parent_id, child_id in parent_of_pairs:
        if parent_id not in evidence_node_ids or child_id not in evidence_node_ids:
            continue

        if child_id in children[parent_id]:
            continue

        children[parent_id].add(child_id)
        indegree[child_id] += 1

    ready = sorted(node_id for node_id, degree in indegree.items() if degree == 0)

    processed: set[str] = set()

    while ready:
        node_id = ready.pop(0)
        processed.add(node_id)

        for child_id in sorted(
            children.get(
                node_id,
                set(),
            )
        ):
            indegree[child_id] -= 1

            if indegree[child_id] == 0:
                ready.append(child_id)
                ready.sort()

    return sorted(evidence_node_ids - processed)


def _incoming_has_asset_edge(
    graph: NCCGraph,
    asset_id: str,
) -> bool:
    """Return whether an asset has an incoming HAS_ASSET edge."""
    for source_id in graph.predecessors(asset_id):
        edge_data = graph.get_edge_data(
            source_id,
            asset_id,
        )

        if edge_data is None:
            continue

        if any(
            attributes.get("edge_type") == GraphEdgeType.HAS_ASSET.value
            for attributes in edge_data.values()
        ):
            return True

    return False


def validate_graph_integrity(
    graph: NCCGraph,
    records: list[EvidenceRecord],
) -> GraphIntegrityReport:
    """Validate graph structure against canonical evidence records."""
    records_by_id = {record.record_id: record for record in records}

    expected_evidence_ids = set(records_by_id)

    expected_asset_paths = {
        record_asset_path for record in records for record_asset_path in record.asset_paths
    }

    expected_asset_ids = {
        asset_node_id(record_asset_path) for record_asset_path in expected_asset_paths
    }

    evidence_node_ids: set[str] = set()
    asset_node_ids: set[str] = set()
    invalid_node_kind_ids: list[str] = []

    for node_id, node_attributes in graph.nodes(data=True):
        node_kind = node_attributes.get("node_kind")

        if node_kind == GraphNodeKind.EVIDENCE.value:
            evidence_node_ids.add(node_id)

        elif node_kind == GraphNodeKind.ASSET.value:
            asset_node_ids.add(node_id)

        else:
            invalid_node_kind_ids.append(node_id)

    missing_evidence_node_ids = sorted(expected_evidence_ids - evidence_node_ids)

    unexpected_evidence_node_ids = sorted(evidence_node_ids - expected_evidence_ids)

    missing_asset_node_ids = sorted(expected_asset_ids - asset_node_ids)

    unexpected_asset_node_ids = sorted(asset_node_ids - expected_asset_ids)

    evidence_attribute_mismatch_ids: list[str] = []

    for record_id in sorted(expected_evidence_ids & evidence_node_ids):
        record = records_by_id[record_id]

        expected_attributes = _evidence_attributes(record)

        actual_attributes = graph.nodes[record_id]

        if any(
            actual_attributes.get(attribute_name) != expected_value
            for attribute_name, expected_value in expected_attributes.items()
        ):
            evidence_attribute_mismatch_ids.append(record_id)

    asset_attribute_mismatch_ids: list[str] = []

    for record_asset_path in sorted(expected_asset_paths):
        node_id = asset_node_id(record_asset_path)

        if node_id not in asset_node_ids:
            continue

        actual_attributes = graph.nodes[node_id]

        expected_attributes = {
            "node_kind": GraphNodeKind.ASSET.value,
            "asset_path": record_asset_path,
            "label": Path(record_asset_path).name,
        }

        if any(
            actual_attributes.get(attribute_name) != expected_value
            for attribute_name, expected_value in expected_attributes.items()
        ):
            asset_attribute_mismatch_ids.append(node_id)

    expected_parent_of = {
        (
            record.parent_record_id,
            record.record_id,
        )
        for record in records
        if record.parent_record_id is not None
    }

    expected_child_of = {
        (
            record.record_id,
            record.parent_record_id,
        )
        for record in records
        if record.parent_record_id is not None
    }

    source_lookup = {
        record.source_id: record.record_id for record in records if record.source_id is not None
    }

    expected_references: set[tuple[str, str, str]] = set()

    for record in records:
        for href in record.hrefs:
            if not href.startswith("#"):
                continue

            href_target_source_id = href.removeprefix("#")

            href_target_record_id = source_lookup.get(href_target_source_id)

            if href_target_record_id is None:
                continue

            expected_references.add(
                (
                    record.record_id,
                    href_target_record_id,
                    ReferenceKind.HREF.value,
                )
            )

        for reference in record.references:
            reference_target_record_id = source_lookup.get(reference)

            if reference_target_record_id is None:
                continue

            expected_references.add(
                (
                    record.record_id,
                    reference_target_record_id,
                    ReferenceKind.REFERENCE.value,
                )
            )

    expected_asset_edges = {
        (
            record.record_id,
            asset_node_id(record_asset_path),
        )
        for record in records
        for record_asset_path in record.asset_paths
    }

    actual_parent_of: set[tuple[str, str]] = set()

    actual_child_of: set[tuple[str, str]] = set()

    actual_references: set[tuple[str, str, str]] = set()

    actual_asset_edges: set[tuple[str, str]] = set()

    invalid_reference_edges: list[GraphEdgeIssue] = []

    invalid_asset_edges: list[GraphEdgeIssue] = []

    unknown_edge_type_edges: list[GraphEdgeIssue] = []

    known_edge_types = {graph_edge_type.value for graph_edge_type in GraphEdgeType}

    valid_reference_kinds = {reference_kind.value for reference_kind in ReferenceKind}

    for (
        source_id,
        target_id,
        edge_key,
        edge_attributes,
    ) in graph.edges(
        keys=True,
        data=True,
    ):
        edge_type_value = edge_attributes.get("edge_type")

        if edge_type_value not in known_edge_types:
            unknown_edge_type_edges.append(
                GraphEdgeIssue(
                    source=source_id,
                    target=target_id,
                    key=str(edge_key),
                    reason=(f"Unknown edge type: {edge_type_value}"),
                )
            )
            continue

        if edge_type_value == GraphEdgeType.PARENT_OF.value:
            actual_parent_of.add(
                (
                    source_id,
                    target_id,
                )
            )

        elif edge_type_value == GraphEdgeType.CHILD_OF.value:
            actual_child_of.add(
                (
                    source_id,
                    target_id,
                )
            )

        elif edge_type_value == GraphEdgeType.REFERENCES.value:
            reference_reasons: list[str] = []

            source_node_kind = graph.nodes[source_id].get("node_kind")

            target_node_kind = graph.nodes[target_id].get("node_kind")

            if source_node_kind != GraphNodeKind.EVIDENCE.value:
                reference_reasons.append("reference source is not evidence")

            if target_node_kind != GraphNodeKind.EVIDENCE.value:
                reference_reasons.append("reference target is not evidence")

            edge_reference_kind = edge_attributes.get("reference_kind")

            if edge_reference_kind not in valid_reference_kinds:
                reference_reasons.append("invalid reference_kind")

            target_node_source_id = graph.nodes[target_id].get("source_id")

            edge_target_source_id = edge_attributes.get("target_source_id")

            if edge_target_source_id != target_node_source_id:
                reference_reasons.append("target_source_id does not match target node")

            edge_reference_value = edge_attributes.get("reference_value")

            if (
                edge_reference_kind == ReferenceKind.HREF.value
                and edge_reference_value != f"#{target_node_source_id}"
            ):
                reference_reasons.append("href reference_value does not match target source ID")

            if (
                edge_reference_kind == ReferenceKind.REFERENCE.value
                and edge_reference_value != target_node_source_id
            ):
                reference_reasons.append("explicit reference_value does not match target source ID")

            if reference_reasons:
                invalid_reference_edges.append(
                    GraphEdgeIssue(
                        source=source_id,
                        target=target_id,
                        key=str(edge_key),
                        reason="; ".join(reference_reasons),
                    )
                )

            if isinstance(
                edge_reference_kind,
                str,
            ):
                actual_references.add(
                    (
                        source_id,
                        target_id,
                        edge_reference_kind,
                    )
                )

        elif edge_type_value == GraphEdgeType.HAS_ASSET.value:
            asset_reasons: list[str] = []

            source_node_kind = graph.nodes[source_id].get("node_kind")

            target_node_kind = graph.nodes[target_id].get("node_kind")

            if source_node_kind != GraphNodeKind.EVIDENCE.value:
                asset_reasons.append("asset edge source is not evidence")

            if target_node_kind != GraphNodeKind.ASSET.value:
                asset_reasons.append("asset edge target is not an asset")

            edge_asset_path = edge_attributes.get("asset_path")

            if not isinstance(
                edge_asset_path,
                str,
            ):
                asset_reasons.append("asset_path is missing or invalid")

            else:
                expected_asset_target_id = asset_node_id(edge_asset_path)

                if target_id != expected_asset_target_id:
                    asset_reasons.append("asset target node ID does not match asset_path")

                target_asset_path = graph.nodes[target_id].get("asset_path")

                if target_asset_path != edge_asset_path:
                    asset_reasons.append("asset edge path does not match target node asset_path")

            if asset_reasons:
                invalid_asset_edges.append(
                    GraphEdgeIssue(
                        source=source_id,
                        target=target_id,
                        key=str(edge_key),
                        reason="; ".join(asset_reasons),
                    )
                )

            actual_asset_edges.add(
                (
                    source_id,
                    target_id,
                )
            )

    missing_parent_of = expected_parent_of - actual_parent_of

    unexpected_parent_of = actual_parent_of - expected_parent_of

    missing_child_of = expected_child_of - actual_child_of

    unexpected_child_of = actual_child_of - expected_child_of

    missing_references = expected_references - actual_references

    unexpected_references = actual_references - expected_references

    missing_asset_edges = expected_asset_edges - actual_asset_edges

    unexpected_asset_edges = actual_asset_edges - expected_asset_edges

    hierarchy_cycle_node_ids = _cycle_nodes(
        evidence_node_ids=evidence_node_ids,
        parent_of_pairs=actual_parent_of,
    )

    orphan_asset_node_ids = sorted(
        node_id
        for node_id in asset_node_ids
        if not _incoming_has_asset_edge(
            graph,
            node_id,
        )
    )

    integrity_passed = not any(
        (
            missing_evidence_node_ids,
            unexpected_evidence_node_ids,
            evidence_attribute_mismatch_ids,
            missing_asset_node_ids,
            unexpected_asset_node_ids,
            asset_attribute_mismatch_ids,
            invalid_node_kind_ids,
            missing_parent_of,
            unexpected_parent_of,
            missing_child_of,
            unexpected_child_of,
            hierarchy_cycle_node_ids,
            missing_references,
            unexpected_references,
            invalid_reference_edges,
            missing_asset_edges,
            unexpected_asset_edges,
            invalid_asset_edges,
            unknown_edge_type_edges,
            orphan_asset_node_ids,
        )
    )

    return GraphIntegrityReport(
        canonical_record_count=len(records),
        graph_node_count=graph.number_of_nodes(),
        graph_edge_count=graph.number_of_edges(),
        evidence_node_count=len(evidence_node_ids),
        asset_node_count=len(asset_node_ids),
        missing_evidence_node_ids=(missing_evidence_node_ids),
        unexpected_evidence_node_ids=(unexpected_evidence_node_ids),
        evidence_attribute_mismatch_ids=(evidence_attribute_mismatch_ids),
        missing_asset_node_ids=(missing_asset_node_ids),
        unexpected_asset_node_ids=(unexpected_asset_node_ids),
        asset_attribute_mismatch_ids=(asset_attribute_mismatch_ids),
        invalid_node_kind_ids=sorted(invalid_node_kind_ids),
        missing_parent_of_edges=_edge_pairs(missing_parent_of),
        unexpected_parent_of_edges=_edge_pairs(unexpected_parent_of),
        missing_child_of_edges=_edge_pairs(missing_child_of),
        unexpected_child_of_edges=_edge_pairs(unexpected_child_of),
        hierarchy_cycle_node_ids=(hierarchy_cycle_node_ids),
        missing_reference_edges=_reference_edges(missing_references),
        unexpected_reference_edges=(_reference_edges(unexpected_references)),
        invalid_reference_edges=sorted(
            invalid_reference_edges,
            key=lambda issue: (
                issue.source,
                issue.target,
                issue.key,
            ),
        ),
        missing_asset_edges=_edge_pairs(missing_asset_edges),
        unexpected_asset_edges=_edge_pairs(unexpected_asset_edges),
        invalid_asset_edges=sorted(
            invalid_asset_edges,
            key=lambda issue: (
                issue.source,
                issue.target,
                issue.key,
            ),
        ),
        unknown_edge_type_edges=sorted(
            unknown_edge_type_edges,
            key=lambda issue: (
                issue.source,
                issue.target,
                issue.key,
            ),
        ),
        orphan_asset_node_ids=(orphan_asset_node_ids),
        integrity_passed=integrity_passed,
    )
