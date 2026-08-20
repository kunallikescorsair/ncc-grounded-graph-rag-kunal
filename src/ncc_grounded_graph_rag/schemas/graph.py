"""Schemas for the deterministic NCC knowledge graph."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class GraphNodeKind(StrEnum):
    """Kinds of nodes stored in the NCC graph."""

    EVIDENCE = "evidence"
    ASSET = "asset"


class GraphEdgeType(StrEnum):
    """Auditable relationship types stored in the NCC graph."""

    PARENT_OF = "parent_of"
    CHILD_OF = "child_of"
    REFERENCES = "references"
    HAS_ASSET = "has_asset"


class ReferenceKind(StrEnum):
    """Source mechanism for a reference edge."""

    HREF = "href"
    REFERENCE = "reference"


class GraphBuildReport(BaseModel):
    """Summary of deterministic NCC graph construction."""

    model_config = ConfigDict(frozen=True)

    canonical_record_count: int = Field(ge=0)

    evidence_node_count: int = Field(ge=0)
    asset_node_count: int = Field(ge=0)
    total_node_count: int = Field(ge=0)

    parent_of_edge_count: int = Field(ge=0)
    child_of_edge_count: int = Field(ge=0)

    href_reference_edge_count: int = Field(ge=0)
    explicit_reference_edge_count: int = Field(ge=0)

    has_asset_edge_count: int = Field(ge=0)
    total_edge_count: int = Field(ge=0)

    external_href_values_skipped: int = Field(ge=0)
    noncanonical_href_values_skipped: int = Field(ge=0)
    noncanonical_reference_values_skipped: int = Field(ge=0)
