"""Schemas shared by NCC retrieval components."""

from typing import Literal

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

    score: float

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


class VectorSearchResponse(BaseModel):
    """Complete response from vector retrieval."""

    model_config = ConfigDict(frozen=True)

    query: str
    model_name: str

    top_k: int = Field(ge=1)
    result_count: int = Field(ge=0)

    results: list[RetrievalResult]


class VectorIndexSummary(BaseModel):
    """Summary of a persisted canonical vector index."""

    model_config = ConfigDict(frozen=True)

    model_name: str
    query_prefix: str

    record_count: int = Field(ge=0)
    embedding_dimension: int = Field(ge=1)

    index_path: str


class HybridRetrievalResult(RetrievalResult):
    """One RRF-fused lexical/vector retrieval result."""

    lexical_rank: int | None = Field(
        default=None,
        ge=1,
    )

    vector_rank: int | None = Field(
        default=None,
        ge=1,
    )

    lexical_score: float | None = None
    vector_score: float | None = None


class HybridSearchResponse(BaseModel):
    """Complete response from hybrid RRF retrieval."""

    model_config = ConfigDict(frozen=True)

    query: str

    top_k: int = Field(ge=1)
    candidate_k: int = Field(ge=1)
    rrf_k: int = Field(ge=1)

    lexical_result_count: int = Field(ge=0)
    vector_result_count: int = Field(ge=0)
    result_count: int = Field(ge=0)

    results: list[HybridRetrievalResult]


type GraphContextSource = Literal[
    "vector_seed",
    "parent",
    "child",
    "sibling",
    "reference",
]


class GraphContextOrigin(BaseModel):
    """Explain why evidence entered graph-expanded context."""

    model_config = ConfigDict(frozen=True)

    source: GraphContextSource

    seed_record_id: str
    seed_rank: int = Field(ge=1)
    seed_score: float

    graph_distance: int = Field(
        ge=0,
        le=2,
    )


class GraphContextEvidence(BaseModel):
    """One canonical evidence record in graph-expanded context."""

    model_config = ConfigDict(frozen=True)

    record_id: str
    record_type: EvidenceType
    source_order: int = Field(ge=0)

    sptc: str | None
    title: str | None

    citation: str
    text: str

    origins: list[GraphContextOrigin] = Field(min_length=1)


class GraphContextSearchResponse(BaseModel):
    """BGE seeds plus bounded graph-expanded NCC evidence."""

    model_config = ConfigDict(frozen=True)

    query: str

    seed_k: int = Field(ge=1)
    context_limit: int = Field(ge=1)

    seed_count: int = Field(ge=0)
    context_count: int = Field(ge=0)

    evidence: list[GraphContextEvidence]
