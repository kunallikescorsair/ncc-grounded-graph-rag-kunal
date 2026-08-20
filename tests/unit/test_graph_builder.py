"""Tests for deterministic NCC knowledge-graph construction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import networkx as nx

from ncc_grounded_graph_rag.graph.builder import (
    asset_node_id,
    build_ncc_graph,
    graph_to_dict,
)
from ncc_grounded_graph_rag.ingestion.ncc_parser import (
    parse_canonical_records,
)
from ncc_grounded_graph_rag.schemas.graph import (
    GraphEdgeType,
    GraphNodeKind,
    ReferenceKind,
)

type NCCGraph = nx.MultiDiGraph[
    str,
    dict[str, Any],
    dict[str, Any],
]

_SAMPLE_XML = """
<ncc-volume id="volume-1" title="Test Volume">
  <ncc-section id="section-1">
    <sptc>A</sptc>
    <title>Section A</title>

    <clause id="clause-1">
      <sptc>A1G1</sptc>
      <title>Test clause</title>

      <content>
        <p>Base clause text.</p>

        <a href="#section-1">
          Canonical href
        </a>

        <a href="#xml-only-anchor">
          XML-only href
        </a>

        <a href="https://example.com">
          External href
        </a>

        <span id="xml-only-anchor">
          XML-only target
        </span>

        <xref reference="section-1" />
      </content>

      <subclause
          id="subclause-1"
          num="1"
          title="Requirement"
      >
        <content>
          <p>Requirement text.</p>
        </content>
      </subclause>

      <image-reference
          id="image-reference-1"
          num="Figure 1"
      >
        <title>Example figure</title>
        <img src="example.svg" />
      </image-reference>
    </clause>
  </ncc-section>
</ncc-volume>
""".strip()


def write_fixture(
    tmp_path: Path,
) -> Path:
    """Write the reusable graph-builder XML fixture."""
    xml_path = tmp_path / "contents.xml"

    xml_path.write_text(
        _SAMPLE_XML,
        encoding="utf-8",
    )

    return xml_path


def edge_types_between(
    graph: NCCGraph,
    source: str,
    target: str,
) -> set[str]:
    """Return relationship types between two graph nodes."""
    edge_data = graph.get_edge_data(
        source,
        target,
    )

    if edge_data is None:
        return set()

    return {str(attributes["edge_type"]) for attributes in edge_data.values()}


def test_graph_contains_one_node_per_evidence_record(
    tmp_path: Path,
) -> None:
    """Every canonical record must become an evidence node."""
    records = parse_canonical_records(write_fixture(tmp_path))

    graph, report = build_ncc_graph(records)

    assert isinstance(graph, nx.MultiDiGraph)

    assert report.evidence_node_count == len(records)

    evidence_nodes = [
        node_id
        for node_id, attributes in graph.nodes(data=True)
        if (attributes["node_kind"] == GraphNodeKind.EVIDENCE.value)
    ]

    assert len(evidence_nodes) == len(records)


def test_hierarchy_edges_are_bidirectional(
    tmp_path: Path,
) -> None:
    """Parent relationships must be traversable both ways."""
    records = parse_canonical_records(write_fixture(tmp_path))

    graph, _ = build_ncc_graph(records)

    assert GraphEdgeType.PARENT_OF.value in edge_types_between(
        graph,
        "clause-1",
        "subclause-1",
    )

    assert GraphEdgeType.CHILD_OF.value in edge_types_between(
        graph,
        "subclause-1",
        "clause-1",
    )


def test_only_canonical_reference_targets_become_edges(
    tmp_path: Path,
) -> None:
    """XML-only and external hrefs must not become graph edges."""
    records = parse_canonical_records(write_fixture(tmp_path))

    graph, report = build_ncc_graph(records)

    reference_edges = [
        (
            source,
            target,
            attributes,
        )
        for source, target, attributes in graph.edges(
            keys=False,
            data=True,
        )
        if (attributes["edge_type"] == GraphEdgeType.REFERENCES.value)
    ]

    assert len(reference_edges) == 2

    assert all(target == "section-1" for _, target, _ in reference_edges)

    reference_kinds = {attributes["reference_kind"] for _, _, attributes in reference_edges}

    assert reference_kinds == {
        ReferenceKind.HREF.value,
        ReferenceKind.REFERENCE.value,
    }

    assert report.href_reference_edge_count == 1
    assert report.explicit_reference_edge_count == 1

    assert report.external_href_values_skipped == 1

    assert report.noncanonical_href_values_skipped == 1


def test_asset_nodes_and_edges_are_created(
    tmp_path: Path,
) -> None:
    """Evidence assets should become explicit graph nodes."""
    records = parse_canonical_records(write_fixture(tmp_path))

    graph, report = build_ncc_graph(records)

    node_id = asset_node_id("example.svg")

    assert node_id in graph

    assert graph.nodes[node_id]["node_kind"] == GraphNodeKind.ASSET.value

    assert GraphEdgeType.HAS_ASSET.value in edge_types_between(
        graph,
        "image-reference-1",
        node_id,
    )

    assert report.asset_node_count == 1
    assert report.has_asset_edge_count == 1


def test_graph_build_is_deterministic(
    tmp_path: Path,
) -> None:
    """Repeated builds must produce identical graph exports."""
    records = parse_canonical_records(write_fixture(tmp_path))

    first_graph, first_report = build_ncc_graph(records)

    second_graph, second_report = build_ncc_graph(records)

    assert graph_to_dict(
        first_graph,
        first_report,
    ) == graph_to_dict(
        second_graph,
        second_report,
    )
