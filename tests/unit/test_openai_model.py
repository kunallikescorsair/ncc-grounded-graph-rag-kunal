"""Tests for the OpenAI grounded-answer model adapter."""

from typing import cast
from unittest.mock import MagicMock

import pytest
from openai import OpenAI

from ncc_grounded_graph_rag.generation.openai_model import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_OPENAI_MODEL,
    OpenAILanguageModel,
)


def make_client(
    output_text: str = "Grounded answer. [E1]",
) -> tuple[OpenAI, MagicMock]:
    """Create a mocked OpenAI client."""
    client = MagicMock()

    response = MagicMock()
    response.output_text = output_text

    client.responses.create.return_value = response

    return (
        cast(
            OpenAI,
            client,
        ),
        client,
    )


def test_default_configuration() -> None:
    """Adapter should expose deterministic defaults."""
    client, _ = make_client()

    model = OpenAILanguageModel(client=client)

    assert model.model_name == DEFAULT_OPENAI_MODEL

    assert model.max_output_tokens == DEFAULT_MAX_OUTPUT_TOKENS


def test_responses_api_receives_grounded_prompts() -> None:
    """Adapter should map our protocol to Responses API fields."""
    client, mock_client = make_client()

    model = OpenAILanguageModel(
        model_name="test-model",
        max_output_tokens=500,
        client=client,
    )

    answer = model.generate(
        system_prompt="System grounding rules.",
        user_prompt="Question and [E1] evidence.",
    )

    assert answer == ("Grounded answer. [E1]")

    mock_client.responses.create.assert_called_once_with(
        model="test-model",
        instructions="System grounding rules.",
        input="Question and [E1] evidence.",
        max_output_tokens=500,
        store=False,
    )


def test_output_text_is_returned() -> None:
    """Responses API output_text should satisfy LanguageModel."""
    client, _ = make_client(output_text=("A Class 2 building contains two or more units. [E1]"))

    model = OpenAILanguageModel(client=client)

    answer = model.generate(
        system_prompt="Grounding rules.",
        user_prompt="Grounded evidence.",
    )

    assert answer == ("A Class 2 building contains two or more units. [E1]")


def test_empty_model_name_is_rejected() -> None:
    """Model identity is required for reproducibility."""
    client, _ = make_client()

    with pytest.raises(
        ValueError,
        match="model name",
    ):
        OpenAILanguageModel(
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
        OpenAILanguageModel(
            max_output_tokens=0,
            client=client,
        )


def test_empty_prompts_are_rejected() -> None:
    """The adapter must not send empty grounding prompts."""
    client, _ = make_client()

    model = OpenAILanguageModel(client=client)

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
