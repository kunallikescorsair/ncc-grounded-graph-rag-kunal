"""Tests for the Streamlit API client."""

from __future__ import annotations

import httpx
import pytest

from ncc_grounded_graph_rag.application.qa_service import (
    NCCQAResponse,
    QAEvidenceItem,
)
from ncc_grounded_graph_rag.schemas.evidence import (
    EvidenceType,
)
from ncc_grounded_graph_rag.schemas.retrieval import (
    GraphContextOrigin,
)
from ncc_grounded_graph_rag.ui.client import (
    NCCAPIClient,
    NCCAPIError,
)


def make_qa_response() -> NCCQAResponse:
    """Create one valid API QA response."""
    record_id = "record-1"

    evidence = QAEvidenceItem(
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

    return NCCQAResponse(
        question="What does FRL mean?",
        model_name="fake-model",
        status="accepted",
        answer_text=("FRL means Fire Resistance Level [E1]."),
        policy_reason=("Valid grounded answer."),
        cited_evidence_ids=["E1"],
        cited_evidence=[evidence],
        evidence=[evidence],
        seed_k=5,
        context_limit=20,
        seed_count=1,
        context_count=1,
        retrieval_seconds=0.1,
        generation_seconds=0.2,
        total_seconds=0.3,
    )


def test_health_response_is_parsed() -> None:
    """Client should parse the health endpoint."""

    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        assert request.url.path == ("/health")

        return httpx.Response(
            200,
            json={
                "status": "ok",
                "service_ready": True,
                "model_name": "fake-model",
            },
        )

    transport = httpx.MockTransport(handler)

    with httpx.Client(
        transport=transport,
        base_url="http://testserver",
    ) as http_client:
        client = NCCAPIClient(
            base_url="http://testserver",
            client=http_client,
        )

        result = client.health()

    assert result.status == "ok"
    assert result.service_ready
    assert result.model_name == "fake-model"


def test_config_response_is_parsed() -> None:
    """Client should parse public API configuration."""

    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        assert request.url.path == ("/config")

        return httpx.Response(
            200,
            json={
                "model_name": "fake-model",
                "seed_k": 5,
                "context_limit": 20,
                "model_context_length": 8192,
                "max_output_tokens": 500,
            },
        )

    transport = httpx.MockTransport(handler)

    with httpx.Client(
        transport=transport,
        base_url="http://testserver",
    ) as http_client:
        client = NCCAPIClient(
            base_url="http://testserver",
            client=http_client,
        )

        result = client.config()

    assert result.model_name == "fake-model"

    assert result.seed_k == 5
    assert result.context_limit == 20


def test_ask_response_is_parsed() -> None:
    """Client should parse a complete QA response."""
    expected = make_qa_response()

    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        assert request.url.path == "/ask"

        assert request.method == "POST"

        return httpx.Response(
            200,
            json=expected.model_dump(mode="json"),
        )

    transport = httpx.MockTransport(handler)

    with httpx.Client(
        transport=transport,
        base_url="http://testserver",
    ) as http_client:
        client = NCCAPIClient(
            base_url="http://testserver",
            client=http_client,
        )

        result = client.ask("  What does FRL mean?  ")

    assert result.question == "What does FRL mean?"

    assert result.status == "accepted"

    assert result.cited_evidence_ids == ["E1"]


def test_blank_question_is_rejected() -> None:
    """Blank questions should fail before HTTP."""
    client = NCCAPIClient(base_url="http://testserver")

    try:
        with pytest.raises(
            ValueError,
            match="must not be empty",
        ):
            client.ask("   ")
    finally:
        client.close()


def test_http_failure_becomes_api_error() -> None:
    """HTTP failures should become UI-safe API errors."""

    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        return httpx.Response(
            503,
            request=request,
        )

    transport = httpx.MockTransport(handler)

    with httpx.Client(
        transport=transport,
        base_url="http://testserver",
    ) as http_client:
        client = NCCAPIClient(
            base_url="http://testserver",
            client=http_client,
        )

        with pytest.raises(
            NCCAPIError,
            match="HTTP 503",
        ):
            client.health()


def test_connection_failure_becomes_api_error() -> None:
    """Connection errors should become UI-safe errors."""

    def handler(
        request: httpx.Request,
    ) -> httpx.Response:
        raise httpx.ConnectError(
            "connection failed",
            request=request,
        )

    transport = httpx.MockTransport(handler)

    with httpx.Client(
        transport=transport,
        base_url="http://testserver",
    ) as http_client:
        client = NCCAPIClient(
            base_url="http://testserver",
            client=http_client,
        )

        with pytest.raises(
            NCCAPIError,
            match="Unable to connect",
        ):
            client.health()
