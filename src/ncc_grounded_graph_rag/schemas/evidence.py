"""Canonical evidence schemas extracted from the NCC XML corpus."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class EvidenceType(StrEnum):
    """Canonical NCC entity types emitted by the parser."""

    VOLUME = "volume"
    SECTION = "section"
    PART = "part"
    INTRO_PART = "intro_part"
    SCHEDULE_PART = "schedule_part"
    SPECIFICATION = "specification"
    SPEC_TOPIC = "spec_topic"
    SUBTOPIC = "subtopic"
    PAGE = "page"
    GLOSSARY = "glossary"

    CLAUSE = "clause"
    SUBCLAUSE = "subclause"
    CLAUSE_VARIATION = "clause_variation"
    SUBCLAUSE_VARIATION = "subclause_variation"

    GLOSSARY_ENTRY = "glossary_entry"
    GLOSSARY_ENTRY_VARIATION = "glossary_entry_variation"

    TABLE_REFERENCE = "table_reference"
    TABLE_REFERENCE_VARIATION = "table_reference_variation"
    TABLE_VARIATION = "table_variation"

    IMAGE_REFERENCE = "image_reference"
    IMAGE_REFERENCE_VARIATION = "image_reference_variation"

    CALLOUT = "callout"


class CitationSegment(BaseModel):
    """One structural component of an NCC citation path."""

    model_config = ConfigDict(frozen=True)

    record_type: EvidenceType
    record_id: str
    source_id: str | None = None
    label: str


class EvidenceRecord(BaseModel):
    """Canonical evidence record derived from one NCC XML entity."""

    model_config = ConfigDict(frozen=True)

    record_id: str
    source_id: str | None = None
    record_type: EvidenceType
    xml_tag: str

    parent_record_id: str | None = None
    source_order: int = Field(ge=0)
    source_xpath: str

    sptc: str | None = None
    number: str | None = None
    title: str | None = None

    state: str | None = None
    building: str | None = None
    climate: str | None = None
    category: str | None = None

    is_variation: bool = False

    text: str
    citation: str
    citation_path: list[CitationSegment]

    attributes: dict[str, str]
    hrefs: list[str]
    references: list[str]
    asset_paths: list[str]

    table_rows: list[list[str]] = Field(default_factory=list)


class CanonicalRecordSummary(BaseModel):
    """Summary of a canonical-record build."""

    model_config = ConfigDict(frozen=True)

    source_path: str
    output_path: str
    record_count: int = Field(ge=0)
    records_by_type: dict[str, int]
    generated_identifier_count: int = Field(ge=0)
    empty_text_record_count: int = Field(ge=0)
