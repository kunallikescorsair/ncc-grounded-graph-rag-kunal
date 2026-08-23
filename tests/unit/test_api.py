"""Tests for the grounded NCC FastAPI layer."""

from __future__ import annotations

from fastapi.testclient import (
    TestClient,
)

from ncc_grounded_graph_rag.api.app import (
    create_api_app,
)
from ncc_grounded_graph_rag.api.schemas import (
    APIConfig,
)
from ncc_grounded_graph_rag.application.qa_service import (
    NCCQAResponse,
    QAEvidenceItem,
    QAStatus,
)
from ncc_grounded_graph_rag.schemas.evidence import (
    EvidenceType,
)
from ncc_grounded_graph_rag.schemas.retrieval import (
    GraphContextOrigin,
)


def make_config() -> APIConfig:
    """Create public API configuration."""
    return APIConfig(
        model_name="fake-model",
        seed_k=5,
        context_limit=20,
        model_context_length=8192,
        max_output_tokens=500,
    )


def make_evidence() -> QAEvidenceItem:
    """Create one application evidence item."""
    record_id = "record-1"

    return QAEvidenceItem(
        evidence_id="E1",
        record_id=record_id,
        record_type=(EvidenceType.SUBCLAUSE),
        source_order=1,
        sptc="A1",
        title="Example",
        citation=("NCC 2025 Volume One > A1"),
        text="Example NCC evidence.",
        origins=[
            GraphContextOrigin(
                source="vector_seed",
                seed_record_id=record_id,
                seed_rank=1,
                seed_score=1.0,
                graph_distance=0,
            )
        ],
    )


class FakeQAService:
    """Small deterministic service used by API tests."""

    def __init__(
        self,
        *,
        status_value: QAStatus = "accepted",
    ) -> None:
        self.status_value: QAStatus = status_value

        self.questions: list[str] = []

    def ask(
        self,
        question: str,
    ) -> NCCQAResponse:
        """Return a deterministic QA response."""
        self.questions.append(question)

        evidence = make_evidence()

        if self.status_value == "accepted":
            answer_text = "Example grounded answer [E1]."

            cited_ids = ["E1"]

            cited_evidence = [evidence]

        elif self.status_value == "abstained":
            answer_text = (
                "INSUFFICIENT_EVIDENCE: The supplied evidence does not answer the question."
            )

            cited_ids = []

            cited_evidence = []

        else:
            answer_text = "Blocked generated answer."

            cited_ids = []

            cited_evidence = []

        return NCCQAResponse(
            question=question,
            model_name="fake-model",
            status=self.status_value,
            answer_text=answer_text,
            policy_reason="Fake policy reason.",
            cited_evidence_ids=cited_ids,
            cited_evidence=cited_evidence,
            evidence=[evidence],
            seed_k=5,
            context_limit=20,
            seed_count=1,
            context_count=1,
            retrieval_seconds=0.1,
            generation_seconds=0.2,
            total_seconds=0.3,
        )


def test_health_reports_service_ready() -> None:
    """Health endpoint should report initialized QA service."""
    service = FakeQAService()

    factory_calls = 0

    def service_factory() -> FakeQAService:
        nonlocal factory_calls

        factory_calls += 1

        return service

    app = create_api_app(
        config=make_config(),
        service_factory=(service_factory),
    )

    with TestClient(app) as client:
        first = client.get("/health")

        second = client.get("/health")

    assert first.status_code == 200
    assert second.status_code == 200

    assert first.json() == {
        "status": "ok",
        "service_ready": True,
        "model_name": "fake-model",
    }

    assert factory_calls == 1


def test_config_returns_safe_runtime_configuration() -> None:
    """Config endpoint should expose only public settings."""
    service = FakeQAService()

    app = create_api_app(
        config=make_config(),
        service_factory=lambda: service,
    )

    with TestClient(app) as client:
        response = client.get("/config")

    assert response.status_code == 200

    assert response.json() == {
        "model_name": "fake-model",
        "seed_k": 5,
        "context_limit": 20,
        "model_context_length": 8192,
        "max_output_tokens": 500,
    }


def test_ask_returns_qa_response() -> None:
    """POST /ask should delegate to the application service."""
    service = FakeQAService()

    app = create_api_app(
        config=make_config(),
        service_factory=lambda: service,
    )

    with TestClient(app) as client:
        response = client.post(
            "/ask",
            json={"question": ("  What does FRL mean?  ")},
        )

    assert response.status_code == 200

    body = response.json()

    assert body["question"] == ("What does FRL mean?")

    assert body["status"] == "accepted"

    assert body["cited_evidence_ids"] == ["E1"]

    assert body["cited_evidence"][0]["record_id"] == "record-1"

    assert service.questions == ["What does FRL mean?"]


def test_blank_question_returns_422() -> None:
    """Whitespace-only user questions should fail validation."""
    service = FakeQAService()

    app = create_api_app(
        config=make_config(),
        service_factory=lambda: service,
    )

    with TestClient(app) as client:
        response = client.post(
            "/ask",
            json={"question": "   "},
        )

    assert response.status_code == 422

    assert service.questions == []


def test_overlong_question_returns_422() -> None:
    """Very large questions should be rejected."""
    service = FakeQAService()

    app = create_api_app(
        config=make_config(),
        service_factory=lambda: service,
    )

    with TestClient(app) as client:
        response = client.post(
            "/ask",
            json={"question": "x" * 1001},
        )

    assert response.status_code == 422

    assert service.questions == []


def test_blocked_policy_result_is_valid_api_response() -> None:
    """Grounding-policy blocks are application outcomes, not HTTP errors."""
    service = FakeQAService(status_value="blocked")

    app = create_api_app(
        config=make_config(),
        service_factory=lambda: service,
    )

    with TestClient(app) as client:
        response = client.post(
            "/ask",
            json={"question": "Question?"},
        )

    assert response.status_code == 200

    assert response.json()["status"] == "blocked"


def test_openapi_exposes_expected_routes() -> None:
    """OpenAPI should document the public API surface."""
    service = FakeQAService()

    app = create_api_app(
        config=make_config(),
        service_factory=lambda: service,
    )

    with TestClient(app) as client:
        response = client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    assert "/health" in paths
    assert "/config" in paths
    assert "/ask" in paths
