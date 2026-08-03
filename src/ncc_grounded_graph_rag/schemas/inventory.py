"""Schemas for deterministic raw-data inventory records."""

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class FileCategory(StrEnum):
    """Supported categories for supplied NCC project files."""

    XML = "xml"
    XSD = "xsd"
    SVG = "svg"
    GRAPH = "graph"
    GUIDE = "guide"
    SUPPLIED_CODE = "supplied_code"
    OTHER = "other"


class DataFileRecord(BaseModel):
    """Metadata and checksum for one supplied file."""

    model_config = ConfigDict(frozen=True)

    relative_path: str
    file_name: str
    category: FileCategory
    suffix: str
    size_bytes: int = Field(ge=0)
    sha256: str = Field(min_length=64, max_length=64)


class DataInventory(BaseModel):
    """Inventory of all files under one raw corpus directory."""

    model_config = ConfigDict(frozen=True)

    corpus_name: str
    dataset_version: str
    generated_at: datetime
    root_path: str
    file_count: int = Field(ge=0)
    total_size_bytes: int = Field(ge=0)
    files: list[DataFileRecord]
