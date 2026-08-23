"""Tests for the local Ollama language-model adapter."""

from typing import cast
from unittest.mock import MagicMock

import pytest
from ollama import Client

from ncc_grounded_graph_rag.generation.ollama_model import (
    DEFAULT_OLLAMA_CONTEXT_LENGTH,
    DEFAULT_OLLAMA_HOST,
    DEFAULT_OLLAMA_MAX_OUTPUT_TOKENS,
    DEFAULT_OLLAMA_MODEL,
    OllamaLanguageModel,
)


def make_client(
    output_text: str | None = ("Grounded answer. [E1]"),
) -> tuple[Client, MagicMock]:
    """Create a mocked Ollama client."""
    client = MagicMock()

    response = MagicMock()
    response.message.content = output_text

    client.chat.return_value = response

    return (
        cast(
            Client,
            client,
        ),
        client,
    )


def test_default_configuration() -> None:
    """Adapter should expose deterministic defaults."""
    client, _ = make_client()

    model = OllamaLanguageModel(client=client)

    assert model.model_name == DEFAULT_OLLAMA_MODEL

    assert model.max_output_tokens == DEFAULT_OLLAMA_MAX_OUTPUT_TOKENS

    assert model.context_length == DEFAULT_OLLAMA_CONTEXT_LENGTH

    assert model.host == DEFAULT_OLLAMA_HOST

    assert model.temperature == 0.0

    assert model.seed == 42


def test_chat_receives_grounded_prompts() -> None:
    """Adapter should pass grounding prompts to Ollama."""
    client, mock_client = make_client()

    model = OllamaLanguageModel(
        model_name="gemma3:4b",
        max_output_tokens=500,
        context_length=8192,
        client=client,
    )

    answer = model.generate(
        system_prompt="System grounding rules.",
        user_prompt="Question and [E1] evidence.",
    )

    assert answer == ("Grounded answer. [E1]")

    mock_client.chat.assert_called_once_with(
        model="gemma3:4b",
        messages=[
            {
                "role": "system",
                "content": ("System grounding rules."),
            },
            {
                "role": "user",
                "content": ("Question and [E1] evidence."),
            },
        ],
        stream=False,
        options={
            "num_ctx": 8192,
            "num_predict": 500,
            "temperature": 0.0,
            "seed": 42,
        },
    )


def test_output_content_is_returned() -> None:
    """Ollama message content should satisfy LanguageModel."""
    client, _ = make_client("Local grounded answer. [E1]")

    model = OllamaLanguageModel(client=client)

    answer = model.generate(
        system_prompt="Rules.",
        user_prompt="Evidence.",
    )

    assert answer == ("Local grounded answer. [E1]")


def test_empty_model_name_is_rejected() -> None:
    """Model identity is required."""
    client, _ = make_client()

    with pytest.raises(
        ValueError,
        match="model name",
    ):
        OllamaLanguageModel(
            model_name="   ",
            client=client,
        )


def test_invalid_output_token_limit_is_rejected() -> None:
    """Output budget must be positive."""
    client, _ = make_client()

    with pytest.raises(
        ValueError,
        match="max_output_tokens",
    ):
        OllamaLanguageModel(
            max_output_tokens=0,
            client=client,
        )


def test_invalid_context_length_is_rejected() -> None:
    """Context length must be positive."""
    client, _ = make_client()

    with pytest.raises(
        ValueError,
        match="context_length",
    ):
        OllamaLanguageModel(
            context_length=0,
            client=client,
        )


def test_empty_prompts_are_rejected() -> None:
    """Ollama should not receive empty grounding prompts."""
    client, _ = make_client()

    model = OllamaLanguageModel(client=client)

    with pytest.raises(
        ValueError,
        match="system_prompt",
    ):
        model.generate(
            system_prompt=" ",
            user_prompt="Question.",
        )

    with pytest.raises(
        ValueError,
        match="user_prompt",
    ):
        model.generate(
            system_prompt="Rules.",
            user_prompt=" ",
        )
