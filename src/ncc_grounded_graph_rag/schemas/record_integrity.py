"""Schemas for canonical NCC record-integrity validation."""

from pydantic import BaseModel, ConfigDict, Field


class LinkResolutionReport(BaseModel):
    """Resolution statistics for links stored by canonical records."""

    model_config = ConfigDict(frozen=True)

    stored_href_values: int = Field(ge=0)
    internal_href_values: int = Field(ge=0)
    external_href_values: int = Field(ge=0)

    canonical_target_values: int = Field(ge=0)
    xml_only_target_values: int = Field(ge=0)
    unresolved_source_target_values: int = Field(ge=0)

    unique_canonical_targets: int = Field(ge=0)
    unique_xml_only_targets: int = Field(ge=0)
    unique_unresolved_source_targets: int = Field(ge=0)

    xml_only_targets: list[str]
    unresolved_source_targets: list[str]


class ReferenceResolutionReport(BaseModel):
    """Resolution statistics for explicit NCC reference attributes."""

    model_config = ConfigDict(frozen=True)

    stored_reference_values: int = Field(ge=0)

    canonical_target_values: int = Field(ge=0)
    xml_only_target_values: int = Field(ge=0)
    unresolved_source_target_values: int = Field(ge=0)

    unique_canonical_targets: int = Field(ge=0)
    unique_xml_only_targets: int = Field(ge=0)
    unique_unresolved_source_targets: int = Field(ge=0)

    xml_only_targets: list[str]
    unresolved_source_targets: list[str]


class CanonicalRecordIntegrityReport(BaseModel):
    """Integrity report for one canonical NCC record collection."""

    model_config = ConfigDict(frozen=True)

    source_xml_path: str
    canonical_records_path: str | None

    record_count: int = Field(ge=0)
    unique_record_ids: int = Field(ge=0)
    generated_identifier_count: int = Field(ge=0)

    duplicate_record_ids: list[str]
    duplicate_source_ids: list[str]

    source_order_is_contiguous: bool
    duplicate_source_orders: list[int]
    duplicate_source_xpaths: list[str]

    unresolved_parent_record_ids: dict[str, str]
    parent_cycle_record_ids: list[str]

    citation_path_mismatch_record_ids: list[str]
    citation_render_mismatch_record_ids: list[str]

    table_rows_on_non_table_record_ids: list[str]
    missing_asset_paths: list[str]

    empty_text_records_by_type: dict[str, int]

    href_resolution: LinkResolutionReport
    reference_resolution: ReferenceResolutionReport

    integrity_passed: bool
