"""Tests for deterministic NCC graph traversal."""

from pathlib import Path

from ncc_grounded_graph_rag.graph.builder import (
    NCCGraph,
    build_ncc_graph,
)
from ncc_grounded_graph_rag.graph.traversal import (
    expand_neighborhood,
    get_ancestors,
    get_children,
    get_descendants,
    get_incoming_references,
    get_outgoing_references,
    get_parent,
    shortest_path,
)
from ncc_grounded_graph_rag.ingestion.ncc_parser import (
    parse_canonical_records,
)
from ncc_grounded_graph_rag.schemas.graph import (
    GraphEdgeType,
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


def build_fixture_graph(
    tmp_path: Path,
) -> NCCGraph:
    """Build the reusable traversal graph fixture."""
    xml_path = tmp_path / "contents.xml"

    xml_path.write_text(
        _SAMPLE_XML,
        encoding="utf-8",
    )

    records = parse_canonical_records(xml_path)

    graph, _ = build_ncc_graph(records)

    return graph


def test_parent_and_children_traversal(
    tmp_path: Path,
) -> None:
    """Direct hierarchy traversal should be deterministic."""
    graph = build_fixture_graph(tmp_path)

    assert (
        get_parent(
            graph,
            "subclause-1",
        )
        == "clause-1"
    )

    assert get_children(
        graph,
        "section-1",
    ) == [
        "clause-1",
        "clause-2",
    ]


def test_ancestor_traversal(
    tmp_path: Path,
) -> None:
    """Ancestors should be returned nearest-parent first."""
    graph = build_fixture_graph(tmp_path)

    assert get_ancestors(
        graph,
        "subclause-1",
    ) == [
        "clause-1",
        "section-1",
        "volume-1",
    ]


def test_descendant_traversal(
    tmp_path: Path,
) -> None:
    """Descendants should use deterministic breadth-first order."""
    graph = build_fixture_graph(tmp_path)

    assert get_descendants(
        graph,
        "section-1",
    ) == [
        "clause-1",
        "clause-2",
        "subclause-1",
    ]


def test_reference_traversal(
    tmp_path: Path,
) -> None:
    """Reference relationships should be traversable both ways."""
    graph = build_fixture_graph(tmp_path)

    assert get_outgoing_references(
        graph,
        "clause-1",
    ) == [
        "clause-2",
    ]

    assert get_incoming_references(
        graph,
        "clause-2",
    ) == [
        "clause-1",
    ]


def test_neighborhood_expansion(
    tmp_path: Path,
) -> None:
    """One-hop graph expansion should respect selected edges."""
    graph = build_fixture_graph(tmp_path)

    result = expand_neighborhood(
        graph=graph,
        node_id="clause-1",
        max_hops=1,
        edge_types={
            GraphEdgeType.PARENT_OF,
            GraphEdgeType.CHILD_OF,
            GraphEdgeType.REFERENCES,
        },
    )

    assert result == [
        "section-1",
        "subclause-1",
        "clause-2",
    ]


def test_shortest_path_uses_selected_relationships(
    tmp_path: Path,
) -> None:
    """Shortest paths should support relationship filtering."""
    graph = build_fixture_graph(tmp_path)

    path = shortest_path(
        graph=graph,
        source="subclause-1",
        target="clause-2",
        edge_types={
            GraphEdgeType.PARENT_OF,
            GraphEdgeType.CHILD_OF,
            GraphEdgeType.REFERENCES,
        },
    )

    assert path == [
        "subclause-1",
        "clause-1",
        "clause-2",
    ]
