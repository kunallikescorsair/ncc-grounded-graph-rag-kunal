"""Tests for NCC graph-integrity validation."""

from pathlib import Path

from ncc_grounded_graph_rag.graph.builder import (
    NCCGraph,
    build_ncc_graph,
)
from ncc_grounded_graph_rag.ingestion.ncc_parser import (
    parse_canonical_records,
)
from ncc_grounded_graph_rag.schemas.evidence import (
    EvidenceRecord,
)
from ncc_grounded_graph_rag.schemas.graph import (
    GraphEdgeType,
)
from ncc_grounded_graph_rag.validation.graph_integrity import (
    validate_graph_integrity,
)

_SAMPLE_XML = """
<ncc-volume id="volume-1" title="Test Volume">
  <ncc-section id="section-1">
    <sptc>A</sptc>
    <title>Section A</title>

    <clause id="clause-1">
      <sptc>A1G1</sptc>
      <title>First clause</title>

      <content>
        <p>First clause text.</p>
        <a href="#clause-2">Second clause</a>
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

    <clause id="clause-2">
      <sptc>A1G2</sptc>
      <title>Second clause</title>

      <content>
        <p>Second clause text.</p>
      </content>
    </clause>
  </ncc-section>
</ncc-volume>
""".strip()


def build_fixture(
    tmp_path: Path,
) -> tuple[
    NCCGraph,
    list[EvidenceRecord],
]:
    """Build reusable canonical records and graph."""
    xml_path = tmp_path / "contents.xml"

    xml_path.write_text(
        _SAMPLE_XML,
        encoding="utf-8",
    )

    records = parse_canonical_records(xml_path)

    graph, _ = build_ncc_graph(records)

    return graph, records


def test_valid_graph_passes_integrity_validation(
    tmp_path: Path,
) -> None:
    """A graph produced by the builder should pass validation."""
    graph, records = build_fixture(tmp_path)

    report = validate_graph_integrity(
        graph=graph,
        records=records,
    )

    assert report.integrity_passed is True

    assert report.missing_evidence_node_ids == []
    assert report.unexpected_evidence_node_ids == []

    assert report.missing_parent_of_edges == []
    assert report.unexpected_parent_of_edges == []

    assert report.missing_child_of_edges == []
    assert report.unexpected_child_of_edges == []

    assert report.hierarchy_cycle_node_ids == []

    assert report.missing_reference_edges == []
    assert report.unexpected_reference_edges == []
    assert report.invalid_reference_edges == []

    assert report.missing_asset_edges == []
    assert report.unexpected_asset_edges == []
    assert report.invalid_asset_edges == []

    assert report.orphan_asset_node_ids == []


def test_missing_evidence_node_is_detected(
    tmp_path: Path,
) -> None:
    """Removing canonical evidence must fail validation."""
    graph, records = build_fixture(tmp_path)

    graph.remove_node("subclause-1")

    report = validate_graph_integrity(
        graph=graph,
        records=records,
    )

    assert report.integrity_passed is False

    assert "subclause-1" in report.missing_evidence_node_ids


def test_missing_hierarchy_edge_is_detected(
    tmp_path: Path,
) -> None:
    """Missing hierarchy relationships must fail validation."""
    graph, records = build_fixture(tmp_path)

    graph.remove_edge(
        "clause-1",
        "subclause-1",
        key=GraphEdgeType.PARENT_OF.value,
    )

    report = validate_graph_integrity(
        graph=graph,
        records=records,
    )

    assert report.integrity_passed is False

    assert any(
        edge.source == "clause-1" and edge.target == "subclause-1"
        for edge in report.missing_parent_of_edges
    )


def test_invalid_reference_metadata_is_detected(
    tmp_path: Path,
) -> None:
    """Corrupt reference provenance must fail validation."""
    graph, records = build_fixture(tmp_path)

    for (
        _source,
        _target,
        _key,
        attributes,
    ) in graph.edges(
        keys=True,
        data=True,
    ):
        if attributes.get("edge_type") == GraphEdgeType.REFERENCES.value:
            attributes["target_source_id"] = "wrong-target"
            break

    report = validate_graph_integrity(
        graph=graph,
        records=records,
    )

    assert report.integrity_passed is False

    assert len(report.invalid_reference_edges) == 1


def test_missing_shared_asset_relationship_is_detected(
    tmp_path: Path,
) -> None:
    """Removing a required asset relationship must fail validation."""
    graph, records = build_fixture(tmp_path)

    asset_target = next(
        target
        for source, target, attributes in graph.edges(data=True)
        if (
            source == "image-reference-1"
            and attributes.get("edge_type") == GraphEdgeType.HAS_ASSET.value
        )
    )

    edge_data = graph.get_edge_data(
        "image-reference-1",
        asset_target,
    )

    assert edge_data is not None

    asset_key = next(
        key
        for key, attributes in edge_data.items()
        if (attributes.get("edge_type") == GraphEdgeType.HAS_ASSET.value)
    )

    graph.remove_edge(
        "image-reference-1",
        asset_target,
        key=asset_key,
    )

    report = validate_graph_integrity(
        graph=graph,
        records=records,
    )

    assert report.integrity_passed is False

    assert len(report.missing_asset_edges) == 1

    assert asset_target in (report.orphan_asset_node_ids)
