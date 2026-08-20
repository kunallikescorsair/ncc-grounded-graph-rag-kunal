"""Schemas shared by NCC retrieval components."""

from pydantic import BaseModel, ConfigDict, Field

from ncc_grounded_graph_rag.schemas.evidence import (
    EvidenceType,
)


class RetrievalResult(BaseModel):
    """One ranked evidence result returned by a retriever."""

    model_config = ConfigDict(frozen=True)

    rank: int = Field(ge=1)

    record_id: str
    source_id: str | None
    record_type: EvidenceType
    source_order: int = Field(ge=0)

    score: float = Field(ge=0.0)

    sptc: str | None
    title: str | None

    citation: str
    text: str

    matched_terms: list[str]


class LexicalSearchResponse(BaseModel):
    """Complete response from deterministic lexical retrieval."""

    model_config = ConfigDict(frozen=True)

    query: str
    normalized_query_terms: list[str]

    top_k: int = Field(ge=1)
    result_count: int = Field(ge=0)

    results: list[RetrievalResult]
