"""OpenAI Responses API adapter for grounded NCC generation."""

from __future__ import annotations

from openai import OpenAI

DEFAULT_OPENAI_MODEL = "gpt-5.6-luna"
DEFAULT_MAX_OUTPUT_TOKENS = 800


class OpenAILanguageModel:
    """Language-model adapter backed by the OpenAI Responses API."""

    def __init__(
        self,
        model_name: str = DEFAULT_OPENAI_MODEL,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        client: OpenAI | None = None,
    ) -> None:
        """Configure the OpenAI language-model adapter."""
        normalized_model_name = model_name.strip()

        if not normalized_model_name:
            raise ValueError("OpenAI model name must not be empty")

        if max_output_tokens < 1:
            raise ValueError("max_output_tokens must be greater than or equal to 1")

        self._model_name = normalized_model_name

        self._max_output_tokens = max_output_tokens

        self._client = client if client is not None else OpenAI()

    @property
    def model_name(self) -> str:
        """Return the configured OpenAI model identifier."""
        return self._model_name

    @property
    def max_output_tokens(self) -> int:
        """Return the configured output-token limit."""
        return self._max_output_tokens

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """Generate one grounded answer using the Responses API."""
        if not system_prompt.strip():
            raise ValueError("system_prompt must not be empty")

        if not user_prompt.strip():
            raise ValueError("user_prompt must not be empty")

        response = self._client.responses.create(
            model=self._model_name,
            instructions=system_prompt,
            input=user_prompt,
            max_output_tokens=(self._max_output_tokens),
            store=False,
        )

        return response.output_text
