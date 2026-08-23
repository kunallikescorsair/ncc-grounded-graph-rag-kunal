"""Application service for grounded NCC question answering."""

from __future__ import annotations

from collections.abc import Callable
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ncc_grounded_graph_rag.schemas.evidence import (
    EvidenceType,
)
from ncc_grounded_graph_rag.schemas.retrieval import (
    GraphContextOrigin,
    GraphContextSearchResponse,
)

type QAStatus = Literal[
    "accepted",
    "abstained",
    "blocked",
]

type GraphContextSearchFunction = Callable[
    [str],
    GraphContextSearchResponse,
]

type Clock = Callable[[], float]


class GroundedGenerationOutcome(BaseModel):
    """Normalized result returned by the generation layer."""

    model_config = ConfigDict(frozen=True)

    model_name: str = Field(min_length=1)

    status: QAStatus

    answer_text: str

    cited_evidence_ids: list[str] = Field(default_factory=list)

    policy_reason: str | None = None


type GroundedGenerateFunction = Callable[
    [
        str,
        GraphContextSearchResponse,
    ],
    GroundedGenerationOutcome,
]


class QAEvidenceItem(BaseModel):
    """One evidence item exposed by the QA service."""

    model_config = ConfigDict(frozen=True)

    evidence_id: str = Field(min_length=1)

    record_id: str = Field(min_length=1)

    record_type: EvidenceType

    source_order: int = Field(ge=0)

    sptc: str | None

    title: str | None

    citation: str

    text: str

    origins: list[GraphContextOrigin] = Field(min_length=1)


class NCCQAResponse(BaseModel):
    """Stable application response for grounded NCC QA."""

    model_config = ConfigDict(frozen=True)

    question: str = Field(min_length=1)

    model_name: str = Field(min_length=1)

    status: QAStatus

    answer_text: str

    policy_reason: str | None

    cited_evidence_ids: list[str]

    cited_evidence: list[QAEvidenceItem]

    evidence: list[QAEvidenceItem]

    seed_k: int = Field(ge=1)

    context_limit: int = Field(ge=1)

    seed_count: int = Field(ge=0)

    context_count: int = Field(ge=0)

    retrieval_seconds: float = Field(ge=0.0)

    generation_seconds: float = Field(ge=0.0)

    total_seconds: float = Field(ge=0.0)


def _build_service_evidence(
    response: GraphContextSearchResponse,
) -> list[QAEvidenceItem]:
    """Assign stable E1, E2, ... IDs to ordered graph evidence."""
    return [
        QAEvidenceItem(
            evidence_id=f"E{index}",
            record_id=evidence.record_id,
            record_type=evidence.record_type,
            source_order=evidence.source_order,
            sptc=evidence.sptc,
            title=evidence.title,
            citation=evidence.citation,
            text=evidence.text,
            origins=evidence.origins,
        )
        for index, evidence in enumerate(
            response.evidence,
            start=1,
        )
    ]


def _validate_cited_evidence_ids(
    *,
    cited_evidence_ids: list[str],
    evidence_by_id: dict[
        str,
        QAEvidenceItem,
    ],
) -> None:
    """Validate generated citations against supplied evidence."""
    if len(cited_evidence_ids) != len(set(cited_evidence_ids)):
        raise ValueError("Generation result contains duplicate evidence IDs")

    unknown_ids = [
        evidence_id for evidence_id in cited_evidence_ids if evidence_id not in evidence_by_id
    ]

    if unknown_ids:
        raise ValueError("Generation result cites unknown evidence IDs: " + ", ".join(unknown_ids))


class NCCQAService:
    """Orchestrate retrieval and grounded generation."""

    def __init__(
        self,
        *,
        search_function: (GraphContextSearchFunction),
        generate_function: (GroundedGenerateFunction),
        clock: Clock = perf_counter,
    ) -> None:
        """Configure reusable QA dependencies."""
        self._search_function = search_function

        self._generate_function = generate_function

        self._clock = clock

    def ask(
        self,
        question: str,
    ) -> NCCQAResponse:
        """Answer one question through the grounded NCC pipeline."""
        normalized_question = question.strip()

        if not normalized_question:
            raise ValueError("Question must not be empty")

        started_at = self._clock()

        search_response = self._search_function(normalized_question)

        retrieval_completed_at = self._clock()

        if search_response.query != normalized_question:
            raise ValueError("Graph search returned a mismatched query")

        if search_response.context_count != len(search_response.evidence):
            raise ValueError("Graph search context_count does not match evidence count")

        evidence = _build_service_evidence(search_response)

        evidence_by_id = {item.evidence_id: item for item in evidence}

        generation = self._generate_function(
            normalized_question,
            search_response,
        )

        generation_completed_at = self._clock()

        _validate_cited_evidence_ids(
            cited_evidence_ids=(generation.cited_evidence_ids),
            evidence_by_id=(evidence_by_id),
        )

        if generation.status == "abstained" and generation.cited_evidence_ids:
            raise ValueError("Abstained generation must not cite evidence")

        cited_evidence = [
            evidence_by_id[evidence_id] for evidence_id in generation.cited_evidence_ids
        ]

        retrieval_seconds = retrieval_completed_at - started_at

        generation_seconds = generation_completed_at - retrieval_completed_at

        total_seconds = generation_completed_at - started_at

        if retrieval_seconds < 0 or generation_seconds < 0 or total_seconds < 0:
            raise ValueError("Clock returned non-monotonic values")

        return NCCQAResponse(
            question=normalized_question,
            model_name=(generation.model_name),
            status=generation.status,
            answer_text=(generation.answer_text),
            policy_reason=(generation.policy_reason),
            cited_evidence_ids=(generation.cited_evidence_ids),
            cited_evidence=(cited_evidence),
            evidence=evidence,
            seed_k=(search_response.seed_k),
            context_limit=(search_response.context_limit),
            seed_count=(search_response.seed_count),
            context_count=(search_response.context_count),
            retrieval_seconds=(retrieval_seconds),
            generation_seconds=(generation_seconds),
            total_seconds=(total_seconds),
        )
