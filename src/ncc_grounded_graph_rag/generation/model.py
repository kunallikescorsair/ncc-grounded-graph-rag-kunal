"""Provider-neutral language-model interface."""

from __future__ import annotations

from typing import Protocol


class LanguageModel(Protocol):
    """Interface implemented by grounded-answer language models."""

    @property
    def model_name(self) -> str:
        """Return the model identifier."""
        ...

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """Generate one answer from grounded prompts."""
        ...
