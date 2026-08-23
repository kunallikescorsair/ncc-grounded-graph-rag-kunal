"""Local Ollama adapter for grounded NCC generation."""

from __future__ import annotations

from ollama import Client

DEFAULT_OLLAMA_MODEL = "gemma3:4b"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_OLLAMA_MAX_OUTPUT_TOKENS = 800
DEFAULT_OLLAMA_CONTEXT_LENGTH = 8192
DEFAULT_OLLAMA_TEMPERATURE = 0.0
DEFAULT_OLLAMA_SEED = 42


class OllamaLanguageModel:
    """Language-model adapter backed by local Ollama."""

    def __init__(
        self,
        model_name: str = DEFAULT_OLLAMA_MODEL,
        max_output_tokens: int = DEFAULT_OLLAMA_MAX_OUTPUT_TOKENS,
        context_length: int = DEFAULT_OLLAMA_CONTEXT_LENGTH,
        temperature: float = DEFAULT_OLLAMA_TEMPERATURE,
        seed: int = DEFAULT_OLLAMA_SEED,
        host: str = DEFAULT_OLLAMA_HOST,
        client: Client | None = None,
    ) -> None:
        """Configure the local Ollama adapter."""
        normalized_model_name = model_name.strip()
        normalized_host = host.strip().rstrip("/")

        if not normalized_model_name:
            raise ValueError("Ollama model name must not be empty")

        if max_output_tokens < 1:
            raise ValueError("max_output_tokens must be greater than or equal to 1")

        if context_length < 1:
            raise ValueError("context_length must be greater than or equal to 1")

        if temperature < 0.0:
            raise ValueError("temperature must be greater than or equal to 0")

        if seed < 0:
            raise ValueError("seed must be greater than or equal to 0")

        if not normalized_host:
            raise ValueError("Ollama host must not be empty")

        self._model_name = normalized_model_name
        self._max_output_tokens = max_output_tokens
        self._context_length = context_length
        self._temperature = temperature
        self._seed = seed
        self._host = normalized_host

        self._client = client if client is not None else Client(host=self._host)

    @property
    def model_name(self) -> str:
        """Return the configured Ollama model."""
        return self._model_name

    @property
    def max_output_tokens(self) -> int:
        """Return the configured output-token limit."""
        return self._max_output_tokens

    @property
    def context_length(self) -> int:
        """Return the configured Ollama context length."""
        return self._context_length

    @property
    def temperature(self) -> float:
        """Return the configured sampling temperature."""
        return self._temperature

    @property
    def seed(self) -> int:
        """Return the configured generation seed."""
        return self._seed

    @property
    def host(self) -> str:
        """Return the configured Ollama host."""
        return self._host

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """Generate one grounded answer locally."""
        if not system_prompt.strip():
            raise ValueError("system_prompt must not be empty")

        if not user_prompt.strip():
            raise ValueError("user_prompt must not be empty")

        response = self._client.chat(
            model=self._model_name,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            stream=False,
            options={
                "num_ctx": self._context_length,
                "num_predict": self._max_output_tokens,
                "temperature": self._temperature,
                "seed": self._seed,
            },
        )

        content = response.message.content

        if content is None:
            return ""

        return content
