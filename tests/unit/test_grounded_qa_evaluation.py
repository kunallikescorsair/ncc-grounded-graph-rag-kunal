"""Tests for end-to-end grounded NCC QA evaluation."""

from ncc_grounded_graph_rag.evaluation.graph_context import (
    GoldenGraphContextQuery,
    GraphContextGoldenSet,
)
from ncc_grounded_graph_rag.evaluation.grounded_qa import (
    GroundedQAEvaluationConfig,
    evaluate_grounded_qa,
)
from ncc_grounded_graph_rag.schemas.answer import (
    GroundedContextPacket,
    GroundedEvidenceItem,
)
from ncc_grounded_graph_rag.schemas.evidence import (
    EvidenceType,
)
from ncc_grounded_graph_rag.schemas.retrieval import (
    GraphContextOrigin,
)


class SequenceLanguageModel:
    """Deterministic model returning configured answers in order."""

    def __init__(
        self,
        responses: list[str],
    ) -> None:
        self._responses = list(responses)

    @property
    def model_name(self) -> str:
        """Return deterministic model identity."""
        return "fake-model"

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """Return the next deterministic answer."""
        del system_prompt
        del user_prompt

        if not self._responses:
            raise RuntimeError("No fake responses remain")

        return self._responses.pop(0)


def make_evidence(
    evidence_id: str,
    record_id: str,
    source_order: int,
) -> GroundedEvidenceItem:
    """Create one canonical grounded evidence item."""
    return GroundedEvidenceItem(
        evidence_id=evidence_id,
        record_id=record_id,
        record_type=(EvidenceType.SUBCLAUSE),
        source_order=source_order,
        sptc="TEST",
        title="Test evidence",
        citation=(f"NCC test citation {record_id}"),
        text=(f"Evidence for {record_id}."),
        origins=[
            GraphContextOrigin(
                source="vector_seed",
                seed_record_id=record_id,
                seed_rank=1,
                seed_score=0.9,
                graph_distance=0,
            )
        ],
    )


def make_context(
    query: str,
    record_ids: list[str],
) -> GroundedContextPacket:
    """Create grounded context with stable E-number IDs."""
    evidence = [
        make_evidence(
            evidence_id=f"E{index}",
            record_id=record_id,
            source_order=index,
        )
        for index, record_id in enumerate(
            record_ids,
            start=1,
        )
    ]

    return GroundedContextPacket(
        query=query,
        evidence_count=len(evidence),
        evidence=evidence,
    )


def make_golden_set() -> GraphContextGoldenSet:
    """Create two manually labelled benchmark queries."""
    return GraphContextGoldenSet(
        queries=[
            GoldenGraphContextQuery(
                query_id="query_one",
                query="Question one?",
                primary_record_ids=["primary-1"],
                support_record_ids=["support-1"],
            ),
            GoldenGraphContextQuery(
                query_id="query_two",
                query="Question two?",
                primary_record_ids=["primary-2"],
                support_record_ids=["support-2"],
            ),
        ]
    )


def make_configuration() -> GroundedQAEvaluationConfig:
    """Create deterministic benchmark configuration."""
    return GroundedQAEvaluationConfig(
        model_name="fake-model",
        seed_k=5,
        context_limit=20,
        max_output_tokens=500,
        model_context_length=8192,
        temperature=0.0,
        seed=42,
    )


def test_cited_labelled_answer_is_measured() -> None:
    """Primary and support citations should resolve to gold records."""
    golden_set = GraphContextGoldenSet(queries=[make_golden_set().queries[0]])

    context = make_context(
        "Question one?",
        [
            "primary-1",
            "support-1",
            "unlabelled-1",
        ],
    )

    model = SequenceLanguageModel([("Primary claim [E1]. Supporting claim [E2].")])

    report = evaluate_grounded_qa(
        golden_set=golden_set,
        context_function=(lambda query: context),
        model=model,
        configuration=(make_configuration()),
        golden_set_path="golden.yaml",
    )

    result = report.queries[0]

    assert result.decision == "accepted"

    assert result.primary_context_recall == 1.0

    assert result.support_context_recall == 1.0

    assert result.primary_citation_recall == 1.0

    assert result.support_citation_recall == 1.0

    assert result.labelled_citation_precision == 1.0


def test_structurally_valid_unlabelled_citation_is_distinguished() -> None:
    """Valid E-number syntax need not point to labelled evidence."""
    golden_set = GraphContextGoldenSet(queries=[make_golden_set().queries[0]])

    context = make_context(
        "Question one?",
        [
            "primary-1",
            "support-1",
            "unlabelled-1",
        ],
    )

    model = SequenceLanguageModel(["Answer citing nearby context [E3]."])

    report = evaluate_grounded_qa(
        golden_set=golden_set,
        context_function=(lambda query: context),
        model=model,
        configuration=(make_configuration()),
        golden_set_path="golden.yaml",
    )

    result = report.queries[0]

    assert result.citation_validation_valid

    assert result.decision == "accepted"

    assert result.labelled_citation_precision == 0.0

    assert result.primary_citation_recall == 0.0


def test_invalid_citation_is_counted_as_blocked() -> None:
    """Unknown evidence IDs should propagate into benchmark metrics."""
    golden_set = GraphContextGoldenSet(queries=[make_golden_set().queries[0]])

    context = make_context(
        "Question one?",
        [
            "primary-1",
            "support-1",
        ],
    )

    model = SequenceLanguageModel(["Unsupported citation [E999]."])

    report = evaluate_grounded_qa(
        golden_set=golden_set,
        context_function=(lambda query: context),
        model=model,
        configuration=(make_configuration()),
        golden_set_path="golden.yaml",
    )

    assert report.metrics.blocked_count == 1

    assert report.metrics.blocked_rate == 1.0

    assert report.metrics.citation_validity_rate == 0.0


def test_abstention_is_counted_separately() -> None:
    """Explicit abstention should not be counted as blocked."""
    golden_set = GraphContextGoldenSet(queries=[make_golden_set().queries[0]])

    context = make_context(
        "Question one?",
        [
            "primary-1",
            "support-1",
        ],
    )

    model = SequenceLanguageModel(
        [("INSUFFICIENT_EVIDENCE: The supplied records are insufficient.")]
    )

    report = evaluate_grounded_qa(
        golden_set=golden_set,
        context_function=(lambda query: context),
        model=model,
        configuration=(make_configuration()),
        golden_set_path="golden.yaml",
    )

    assert report.metrics.abstained_count == 1

    assert report.metrics.abstention_rate == 1.0

    assert report.metrics.blocked_count == 0


def test_aggregate_policy_rates_are_calculated() -> None:
    """Accepted and abstained outcomes should aggregate correctly."""
    golden_set = make_golden_set()

    contexts = {
        "Question one?": make_context(
            "Question one?",
            [
                "primary-1",
                "support-1",
            ],
        ),
        "Question two?": make_context(
            "Question two?",
            [
                "primary-2",
                "support-2",
            ],
        ),
    }

    model = SequenceLanguageModel(
        [
            "Supported answer [E1].",
            ("INSUFFICIENT_EVIDENCE: The evidence is insufficient."),
        ]
    )

    report = evaluate_grounded_qa(
        golden_set=golden_set,
        context_function=(lambda query: contexts[query]),
        model=model,
        configuration=(make_configuration()),
        golden_set_path="golden.yaml",
    )

    metrics = report.metrics

    assert metrics.query_count == 2

    assert metrics.accepted_count == 1
    assert metrics.abstained_count == 1
    assert metrics.blocked_count == 0

    assert metrics.accepted_rate == 0.5
    assert metrics.abstention_rate == 0.5
    assert metrics.blocked_rate == 0.0

    assert metrics.citation_validity_rate == 1.0
