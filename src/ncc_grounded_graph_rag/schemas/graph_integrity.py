"""Schemas for NCC knowledge-graph integrity validation."""

from pydantic import BaseModel, ConfigDict, Field


class GraphEdgePair(BaseModel):
    """Source and target identifiers for one graph relationship."""

    model_config = ConfigDict(frozen=True)

    source: str
    target: str


class GraphReferenceEdge(BaseModel):
    """Expected or observed reference relationship."""

    model_config = ConfigDict(frozen=True)

    source: str
    target: str
    reference_kind: str


class GraphEdgeIssue(BaseModel):
    """One malformed graph edge and the reason it is invalid."""

    model_config = ConfigDict(frozen=True)

    source: str
    target: str
    key: str
    reason: str


class GraphIntegrityReport(BaseModel):
    """Integrity report for the deterministic NCC graph."""

    model_config = ConfigDict(frozen=True)

    canonical_record_count: int = Field(ge=0)

    graph_node_count: int = Field(ge=0)
    graph_edge_count: int = Field(ge=0)

    evidence_node_count: int = Field(ge=0)
    asset_node_count: int = Field(ge=0)

    missing_evidence_node_ids: list[str]
    unexpected_evidence_node_ids: list[str]
    evidence_attribute_mismatch_ids: list[str]

    missing_asset_node_ids: list[str]
    unexpected_asset_node_ids: list[str]
    asset_attribute_mismatch_ids: list[str]

    invalid_node_kind_ids: list[str]

    missing_parent_of_edges: list[GraphEdgePair]
    unexpected_parent_of_edges: list[GraphEdgePair]

    missing_child_of_edges: list[GraphEdgePair]
    unexpected_child_of_edges: list[GraphEdgePair]

    hierarchy_cycle_node_ids: list[str]

    missing_reference_edges: list[GraphReferenceEdge]
    unexpected_reference_edges: list[GraphReferenceEdge]
    invalid_reference_edges: list[GraphEdgeIssue]

    missing_asset_edges: list[GraphEdgePair]
    unexpected_asset_edges: list[GraphEdgePair]
    invalid_asset_edges: list[GraphEdgeIssue]

    unknown_edge_type_edges: list[GraphEdgeIssue]
    orphan_asset_node_ids: list[str]

    integrity_passed: bool
