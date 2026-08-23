"""Schemas exposed by the grounded NCC HTTP API."""

from __future__ import annotations

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


class AskRequest(BaseModel):
    """One user question submitted to the NCC assistant."""

    model_config = ConfigDict(frozen=True)

    question: str = Field(
        min_length=1,
        max_length=1000,
    )

    @field_validator("question")
    @classmethod
    def normalize_question(
        cls,
        value: str,
    ) -> str:
        """Trim user input and reject whitespace-only questions."""
        normalized = value.strip()

        if not normalized:
            raise ValueError("Question must not be empty")

        return normalized


class APIConfig(BaseModel):
    """Safe public runtime configuration."""

    model_config = ConfigDict(frozen=True)

    model_name: str = Field(min_length=1)

    seed_k: int = Field(ge=1)

    context_limit: int = Field(ge=1)

    model_context_length: int = Field(ge=1)

    max_output_tokens: int = Field(ge=1)


class HealthResponse(BaseModel):
    """Health state of the HTTP and QA application layers."""

    model_config = ConfigDict(frozen=True)

    status: Literal["ok"] = "ok"

    service_ready: bool

    model_name: str = Field(min_length=1)
