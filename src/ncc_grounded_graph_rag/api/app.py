"""FastAPI application for grounded NCC question answering."""

from __future__ import annotations

from collections.abc import (
    AsyncIterator,
    Callable,
)
from contextlib import asynccontextmanager
from typing import Protocol, cast

from fastapi import (
    FastAPI,
    HTTPException,
    Request,
    status,
)

from ncc_grounded_graph_rag.api.schemas import (
    APIConfig,
    AskRequest,
    HealthResponse,
)
from ncc_grounded_graph_rag.application.qa_service import (
    NCCQAResponse,
)


class QAService(Protocol):
    """Application service required by the HTTP layer."""

    def ask(
        self,
        question: str,
    ) -> NCCQAResponse:
        """Answer one grounded NCC question."""
        ...


type QAServiceFactory = Callable[
    [],
    QAService,
]


def _require_qa_service(
    request: Request,
) -> QAService:
    """Return the initialized QA service."""
    service = getattr(
        request.app.state,
        "qa_service",
        None,
    )

    if service is None:
        raise HTTPException(
            status_code=(status.HTTP_503_SERVICE_UNAVAILABLE),
            detail=("Grounded NCC QA service is not initialized"),
        )

    return cast(
        QAService,
        service,
    )


def create_api_app(
    *,
    config: APIConfig,
    service_factory: QAServiceFactory,
) -> FastAPI:
    """Create the grounded NCC FastAPI application."""

    @asynccontextmanager
    async def lifespan(
        app: FastAPI,
    ) -> AsyncIterator[None]:
        """Initialize the expensive QA pipeline once."""
        app.state.qa_service = service_factory()

        try:
            yield
        finally:
            app.state.qa_service = None

    app = FastAPI(
        title="Grounded NCC 2025 API",
        description=(
            "Grounded question answering over "
            "NCC 2025 Volume One using vector "
            "retrieval, graph context, local "
            "generation and evidence citations."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get(
        "/health",
        response_model=HealthResponse,
        tags=["system"],
    )
    def health(
        request: Request,
    ) -> HealthResponse:
        """Return lightweight application health."""
        service_ready = (
            getattr(
                request.app.state,
                "qa_service",
                None,
            )
            is not None
        )

        return HealthResponse(
            service_ready=service_ready,
            model_name=config.model_name,
        )

    @app.get(
        "/config",
        response_model=APIConfig,
        tags=["system"],
    )
    def read_config() -> APIConfig:
        """Return safe public runtime configuration."""
        return config

    @app.post(
        "/ask",
        response_model=NCCQAResponse,
        tags=["qa"],
    )
    def ask(
        payload: AskRequest,
        request: Request,
    ) -> NCCQAResponse:
        """Answer one question through the grounded QA service."""
        service = _require_qa_service(request)

        return service.ask(payload.question)

    return app
