"""HTTP client used by the grounded NCC Streamlit interface."""

from __future__ import annotations

from typing import Any

import httpx
from pydantic import ValidationError

from ncc_grounded_graph_rag.api.schemas import (
    APIConfig,
    HealthResponse,
)
from ncc_grounded_graph_rag.application.qa_service import (
    NCCQAResponse,
)


class NCCAPIError(RuntimeError):
    """Raised when the grounded NCC API cannot satisfy a UI request."""


class NCCAPIClient:
    """Small typed client for the grounded NCC FastAPI service."""

    def __init__(
        self,
        *,
        base_url: str,
        timeout_seconds: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        """Configure the API client."""
        normalized_base_url = base_url.strip().rstrip("/")

        if not normalized_base_url:
            raise ValueError("API base URL must not be empty")

        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero")

        self._base_url = normalized_base_url
        self._owns_client = client is None

        self._client = (
            client
            if client is not None
            else httpx.Client(
                base_url=normalized_base_url,
                timeout=timeout_seconds,
            )
        )

    @property
    def base_url(self) -> str:
        """Return the normalized API base URL."""
        return self._base_url

    def close(self) -> None:
        """Close an internally owned HTTP client."""
        if self._owns_client:
            self._client.close()

    def _request_json(
        self,
        *,
        method: str,
        path: str,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute one HTTP request and return a JSON object."""
        try:
            response = self._client.request(
                method,
                path,
                json=json_body,
            )

            response.raise_for_status()

        except httpx.HTTPStatusError as error:
            status_code = error.response.status_code

            raise NCCAPIError(f"Grounded NCC API returned HTTP {status_code}") from error

        except httpx.RequestError as error:
            raise NCCAPIError("Unable to connect to the grounded NCC API") from error

        try:
            payload = response.json()
        except ValueError as error:
            raise NCCAPIError("Grounded NCC API returned invalid JSON") from error

        if not isinstance(payload, dict):
            raise NCCAPIError("Grounded NCC API returned an unexpected JSON payload")

        return payload

    def health(self) -> HealthResponse:
        """Read API health."""
        payload = self._request_json(
            method="GET",
            path="/health",
        )

        try:
            return HealthResponse.model_validate(payload)
        except ValidationError as error:
            raise NCCAPIError("Grounded NCC API returned an invalid health response") from error

    def config(self) -> APIConfig:
        """Read safe API runtime configuration."""
        payload = self._request_json(
            method="GET",
            path="/config",
        )

        try:
            return APIConfig.model_validate(payload)
        except ValidationError as error:
            raise NCCAPIError(
                "Grounded NCC API returned an invalid configuration response"
            ) from error

    def ask(
        self,
        question: str,
    ) -> NCCQAResponse:
        """Ask one grounded NCC question."""
        normalized_question = question.strip()

        if not normalized_question:
            raise ValueError("Question must not be empty")

        payload = self._request_json(
            method="POST",
            path="/ask",
            json_body={"question": normalized_question},
        )

        try:
            return NCCQAResponse.model_validate(payload)
        except ValidationError as error:
            raise NCCAPIError("Grounded NCC API returned an invalid QA response") from error
