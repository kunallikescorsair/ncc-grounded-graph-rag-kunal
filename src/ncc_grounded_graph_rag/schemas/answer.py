"""Schemas for grounded NCC answer generation."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ncc_grounded_graph_rag.schemas.evidence import (
    EvidenceType,
)
from ncc_grounded_graph_rag.schemas.retrieval import (
    GraphContextOrigin,
)


class GroundedEvidenceItem(BaseModel):
    """One canonical NCC record exposed to answer generation."""

    model_config = ConfigDict(frozen=True)

    evidence_id: str = Field(pattern=r"^E[1-9]\d*$")

    record_id: str
    record_type: EvidenceType
    source_order: int = Field(ge=0)

    sptc: str | None
    title: str | None

    citation: str
    text: str

    origins: list[GraphContextOrigin] = Field(min_length=1)


class GroundedContextPacket(BaseModel):
    """Ordered NCC evidence supplied to answer generation."""

    model_config = ConfigDict(frozen=True)

    query: str = Field(min_length=1)

    evidence_count: int = Field(ge=0)

    evidence: list[GroundedEvidenceItem]


class GroundedPromptPayload(BaseModel):
    """Deterministic prompts created from grounded NCC evidence."""

    model_config = ConfigDict(frozen=True)

    query: str = Field(min_length=1)

    evidence_count: int = Field(ge=0)

    system_prompt: str = Field(min_length=1)
    user_prompt: str = Field(min_length=1)


class GroundedGenerationResult(BaseModel):
    """Raw model answer produced from a grounded NCC context."""

    model_config = ConfigDict(frozen=True)

    query: str = Field(min_length=1)
    model_name: str = Field(min_length=1)

    evidence_count: int = Field(ge=0)
    evidence_ids: list[str]

    answer_text: str = Field(min_length=1)


class ValidatedEvidenceCitation(BaseModel):
    """One model citation resolved to canonical NCC evidence."""

    model_config = ConfigDict(frozen=True)

    evidence_id: str = Field(pattern=r"^E[1-9]\d*$")

    record_id: str
    citation: str


class CitationValidationReport(BaseModel):
    """Validation of [E#] citations in one generated answer."""

    model_config = ConfigDict(frozen=True)

    is_valid: bool

    citation_count: int = Field(ge=0)

    cited_evidence_ids: list[str]
    invalid_evidence_ids: list[str]
    malformed_citations: list[str]

    citations: list[ValidatedEvidenceCitation]


type GroundingDecision = Literal[
    "accepted",
    "abstained",
    "blocked",
]


class GroundingPolicyReport(BaseModel):
    """Deterministic decision about one grounded model answer."""

    model_config = ConfigDict(frozen=True)

    decision: GroundingDecision

    is_acceptable: bool
    is_abstention: bool

    reason: str = Field(min_length=1)

    citation_validation: CitationValidationReport
