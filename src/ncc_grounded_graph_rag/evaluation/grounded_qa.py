"""End-to-end evaluation of grounded NCC question answering."""

from __future__ import annotations

from collections.abc import Callable
from time import perf_counter

from pydantic import BaseModel, ConfigDict, Field

from ncc_grounded_graph_rag.evaluation.graph_context import (
    GraphContextGoldenSet,
)
from ncc_grounded_graph_rag.generation.generator import (
    GroundedAnswerGenerator,
)
from ncc_grounded_graph_rag.generation.model import (
    LanguageModel,
)
from ncc_grounded_graph_rag.generation.policy import (
    evaluate_grounding_policy,
)
from ncc_grounded_graph_rag.schemas.answer import (
    GroundedContextPacket,
    GroundingDecision,
)

type GroundedContextFunction = Callable[
    [str],
    GroundedContextPacket,
]

type Clock = Callable[[], float]


class GroundedQAEvaluationConfig(BaseModel):
    """Configuration used for one grounded-QA benchmark run."""

    model_config = ConfigDict(frozen=True)

    model_name: str = Field(min_length=1)

    seed_k: int = Field(ge=1)
    context_limit: int = Field(ge=1)

    max_output_tokens: int = Field(ge=1)

    model_context_length: int | None = Field(
        default=None,
        ge=1,
    )

    temperature: float = Field(ge=0.0)
    seed: int = Field(ge=0)


class GroundedQAQueryEvaluation(BaseModel):
    """Evaluation result for one grounded NCC question."""

    model_config = ConfigDict(frozen=True)

    query_id: str
    query: str

    model_name: str

    decision: GroundingDecision

    is_acceptable: bool
    is_abstention: bool

    answer_text: str

    evidence_count: int = Field(ge=0)

    context_record_ids: list[str]

    cited_evidence_ids: list[str]
    cited_record_ids: list[str]

    invalid_evidence_ids: list[str]
    malformed_citations: list[str]

    citation_validation_valid: bool

    primary_context_recall: float = Field(
        ge=0.0,
        le=1.0,
    )

    support_context_recall: float = Field(
        ge=0.0,
        le=1.0,
    )

    primary_citation_recall: float = Field(
        ge=0.0,
        le=1.0,
    )

    support_citation_recall: float = Field(
        ge=0.0,
        le=1.0,
    )

    labelled_citation_precision: float = Field(
        ge=0.0,
        le=1.0,
    )

    retrieval_seconds: float = Field(ge=0.0)
    generation_seconds: float = Field(ge=0.0)
    total_seconds: float = Field(ge=0.0)


class GroundedQAMetrics(BaseModel):
    """Aggregate metrics for grounded NCC generation."""

    model_config = ConfigDict(frozen=True)

    query_count: int = Field(ge=1)

    accepted_count: int = Field(ge=0)
    abstained_count: int = Field(ge=0)
    blocked_count: int = Field(ge=0)

    accepted_rate: float = Field(
        ge=0.0,
        le=1.0,
    )

    abstention_rate: float = Field(
        ge=0.0,
        le=1.0,
    )

    blocked_rate: float = Field(
        ge=0.0,
        le=1.0,
    )

    citation_valid_count: int = Field(ge=0)

    citation_validity_rate: float = Field(
        ge=0.0,
        le=1.0,
    )

    average_primary_context_recall: float = Field(
        ge=0.0,
        le=1.0,
    )

    average_support_context_recall: float = Field(
        ge=0.0,
        le=1.0,
    )

    average_primary_citation_recall: float = Field(
        ge=0.0,
        le=1.0,
    )

    average_support_citation_recall: float = Field(
        ge=0.0,
        le=1.0,
    )

    valid_citation_count: int = Field(ge=0)

    labelled_citation_count: int = Field(ge=0)

    labelled_citation_precision: float = Field(
        ge=0.0,
        le=1.0,
    )

    average_retrieval_seconds: float = Field(ge=0.0)

    average_generation_seconds: float = Field(ge=0.0)

    average_total_seconds: float = Field(ge=0.0)


class GroundedQAEvaluationReport(BaseModel):
    """Complete end-to-end grounded-QA evaluation report."""

    model_config = ConfigDict(frozen=True)

    golden_set_path: str

    configuration: GroundedQAEvaluationConfig

    metrics: GroundedQAMetrics

    queries: list[GroundedQAQueryEvaluation] = Field(min_length=1)


def _recall(
    expected_record_ids: set[str],
    observed_record_ids: set[str],
) -> float:
    """Calculate recall over manually labelled records."""
    if not expected_record_ids:
        return 0.0

    return len(expected_record_ids & observed_record_ids) / len(expected_record_ids)


def _average(
    values: list[float],
) -> float:
    """Calculate an arithmetic mean."""
    if not values:
        return 0.0

    return sum(values) / len(values)


def evaluate_grounded_qa(
    *,
    golden_set: GraphContextGoldenSet,
    context_function: GroundedContextFunction,
    model: LanguageModel,
    configuration: GroundedQAEvaluationConfig,
    golden_set_path: str,
    clock: Clock = perf_counter,
) -> GroundedQAEvaluationReport:
    """Evaluate the complete grounded NCC QA pipeline."""
    if model.model_name != configuration.model_name:
        raise ValueError("Evaluation configuration model_name does not match the language model")

    generator = GroundedAnswerGenerator(model=model)

    query_results: list[GroundedQAQueryEvaluation] = []

    total_valid_citations = 0
    total_labelled_citations = 0

    for golden_query in golden_set.queries:
        total_start = clock()

        context = context_function(golden_query.query)

        retrieval_end = clock()

        if context.query != golden_query.query:
            raise ValueError("Grounded context returned a mismatched query")

        generation = generator.generate(context)

        generation_end = clock()

        policy = evaluate_grounding_policy(
            generation,
            context,
        )

        total_end = clock()

        validation = policy.citation_validation

        context_record_ids = [evidence.record_id for evidence in context.evidence]

        if len(context_record_ids) != len(set(context_record_ids)):
            raise ValueError("Grounded context contains duplicate record IDs")

        cited_record_ids = [citation.record_id for citation in validation.citations]

        primary_ids = set(golden_query.primary_record_ids)

        support_ids = set(golden_query.support_record_ids)

        labelled_ids = primary_ids | support_ids

        context_ids = set(context_record_ids)

        cited_ids = set(cited_record_ids)

        primary_context_recall = _recall(
            primary_ids,
            context_ids,
        )

        support_context_recall = _recall(
            support_ids,
            context_ids,
        )

        primary_citation_recall = _recall(
            primary_ids,
            cited_ids,
        )

        support_citation_recall = _recall(
            support_ids,
            cited_ids,
        )

        labelled_cited_ids = cited_ids & labelled_ids

        labelled_citation_precision = len(labelled_cited_ids) / len(cited_ids) if cited_ids else 0.0

        total_valid_citations += len(cited_ids)

        total_labelled_citations += len(labelled_cited_ids)

        retrieval_seconds = retrieval_end - total_start

        generation_seconds = generation_end - retrieval_end

        total_seconds = total_end - total_start

        query_results.append(
            GroundedQAQueryEvaluation(
                query_id=(golden_query.query_id),
                query=golden_query.query,
                model_name=(generation.model_name),
                decision=policy.decision,
                is_acceptable=(policy.is_acceptable),
                is_abstention=(policy.is_abstention),
                answer_text=(generation.answer_text),
                evidence_count=(context.evidence_count),
                context_record_ids=(context_record_ids),
                cited_evidence_ids=(validation.cited_evidence_ids),
                cited_record_ids=(cited_record_ids),
                invalid_evidence_ids=(validation.invalid_evidence_ids),
                malformed_citations=(validation.malformed_citations),
                citation_validation_valid=(validation.is_valid),
                primary_context_recall=(primary_context_recall),
                support_context_recall=(support_context_recall),
                primary_citation_recall=(primary_citation_recall),
                support_citation_recall=(support_citation_recall),
                labelled_citation_precision=(labelled_citation_precision),
                retrieval_seconds=(retrieval_seconds),
                generation_seconds=(generation_seconds),
                total_seconds=(total_seconds),
            )
        )

    if not query_results:
        raise ValueError("Grounded-QA evaluation produced no queries")

    query_count = len(query_results)

    accepted_count = sum(result.decision == "accepted" for result in query_results)

    abstained_count = sum(result.decision == "abstained" for result in query_results)

    blocked_count = sum(result.decision == "blocked" for result in query_results)

    citation_valid_count = sum(result.citation_validation_valid for result in query_results)

    if total_valid_citations == 0:
        labelled_citation_precision = 0.0
    else:
        labelled_citation_precision = total_labelled_citations / total_valid_citations

    metrics = GroundedQAMetrics(
        query_count=query_count,
        accepted_count=accepted_count,
        abstained_count=abstained_count,
        blocked_count=blocked_count,
        accepted_rate=(accepted_count / query_count),
        abstention_rate=(abstained_count / query_count),
        blocked_rate=(blocked_count / query_count),
        citation_valid_count=(citation_valid_count),
        citation_validity_rate=(citation_valid_count / query_count),
        average_primary_context_recall=(
            _average([result.primary_context_recall for result in query_results])
        ),
        average_support_context_recall=(
            _average([result.support_context_recall for result in query_results])
        ),
        average_primary_citation_recall=(
            _average([result.primary_citation_recall for result in query_results])
        ),
        average_support_citation_recall=(
            _average([result.support_citation_recall for result in query_results])
        ),
        valid_citation_count=(total_valid_citations),
        labelled_citation_count=(total_labelled_citations),
        labelled_citation_precision=(labelled_citation_precision),
        average_retrieval_seconds=(
            _average([result.retrieval_seconds for result in query_results])
        ),
        average_generation_seconds=(
            _average([result.generation_seconds for result in query_results])
        ),
        average_total_seconds=(_average([result.total_seconds for result in query_results])),
    )

    return GroundedQAEvaluationReport(
        golden_set_path=golden_set_path,
        configuration=configuration,
        metrics=metrics,
        queries=query_results,
    )
