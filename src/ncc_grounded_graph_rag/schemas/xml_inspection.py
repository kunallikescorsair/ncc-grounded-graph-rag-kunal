"""Schemas for XML, XSD, link and asset inspection reports."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class XsdDependencyRecord(BaseModel):
    """Dependencies declared by one XSD file."""

    model_config = ConfigDict(frozen=True)

    file_name: str
    target_namespace: str | None
    includes: list[str]
    imports: list[str]


class XsdValidationResult(BaseModel):
    """Outcome of attempting to compile and apply an XSD."""

    model_config = ConfigDict(frozen=True)

    schema_path: str
    schema_compiled: bool
    xml_valid: bool | None
    errors: list[str]


class LinkIntegrityReport(BaseModel):
    """Integrity statistics for XML identifiers and links."""

    model_config = ConfigDict(frozen=True)

    id_occurrences: int = Field(ge=0)
    unique_ids: int = Field(ge=0)
    duplicate_ids: list[str]

    publishing_id_occurrences: int = Field(ge=0)
    unique_publishing_ids: int = Field(ge=0)

    href_occurrences: int = Field(ge=0)
    internal_fragment_occurrences: int = Field(ge=0)
    external_href_occurrences: int = Field(ge=0)
    unique_fragment_targets: int = Field(ge=0)

    unresolved_fragment_target_count: int = Field(ge=0)
    unresolved_fragment_occurrences: int = Field(ge=0)
    unresolved_fragment_targets: list[str]
    unresolved_fragment_source_types: dict[str, int]

    reference_occurrences: int = Field(ge=0)
    unique_reference_targets: int = Field(ge=0)
    unresolved_reference_targets: list[str]


class SvgIntegrityReport(BaseModel):
    """Comparison between XML SVG references and supplied assets."""

    model_config = ConfigDict(frozen=True)

    xml_svg_reference_values: int = Field(ge=0)
    unique_referenced_svg_files: int = Field(ge=0)
    available_svg_files: int = Field(ge=0)
    missing_svg_files: list[str]
    unreferenced_svg_files: list[str]


class XmlInspectionReport(BaseModel):
    """Complete structural inspection report for an XML corpus."""

    model_config = ConfigDict(frozen=True)

    generated_at: datetime
    source_path: str

    root_raw_tag: str
    root_local_name: str
    root_attributes: dict[str, str]
    namespace_map: dict[str, str]
    top_level_child_count: int = Field(ge=0)
    top_level_child_names: list[str]

    total_elements: int = Field(ge=0)
    unique_element_types: int = Field(ge=0)
    element_counts: dict[str, int]

    unique_attribute_types: int = Field(ge=0)
    attribute_counts: dict[str, int]
    candidate_attribute_samples: dict[str, list[str]]

    link_integrity: LinkIntegrityReport
    xsd_dependencies: list[XsdDependencyRecord]
    xsd_validation: XsdValidationResult
    svg_integrity: SvgIntegrityReport
