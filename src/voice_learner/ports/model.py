"""The model port: what the core asks of a language model, whichever one answers.

One call: a system prompt (a voice's rules, as a rule) and a prompt, and back comes the text with
what it cost. A failure is one of the errors here, never an exception from a provider's SDK; the
core decides what to do about a refusal, an answer cut off, a model that's down or a request
refused, without knowing which provider it was talking to.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class Usage:
    """The tokens one call used, cache reads and writes counted apart."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        """The usage of two calls together."""
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
        )

    def __radd__(self, other: object) -> Usage:
        """Let `sum()` start from 0."""
        if other == 0:
            return self
        return NotImplemented


@dataclass(frozen=True, slots=True)
class Completion:
    """A model's answer: the text, what it used, and which model gave it."""

    text: str
    usage: Usage
    model: str


class ModelError(Exception):
    """A call to the model that didn't produce an answer, and what it used getting there."""

    def __init__(self, message: str, *, usage: Usage | None = None) -> None:
        """Keep the usage: a refused or cut-off call is billed like any other."""
        super().__init__(message)
        self.usage = usage if usage is not None else Usage()


class ModelRefusedError(ModelError):
    """The model declined, and so did any fallback; `category` says why, when it's known."""

    def __init__(
        self, message: str, *, category: str | None = None, usage: Usage | None = None
    ) -> None:
        """Keep the refusal's category and usage."""
        super().__init__(message, usage=usage)
        self.category = category


class ModelCutOffError(ModelError):
    """The answer was cut off unfinished: at the length limit, or by the context window."""


class ModelUnavailableError(ModelError):
    """The model couldn't be reached or was busy; the same call may work later."""


class ModelRejectedError(ModelError):
    """The request was refused as made: credentials, permissions, the model name, the request."""


class Model(Protocol):
    """A language model the core can ask for text."""

    def complete(self, *, system: str, prompt: str) -> Completion:
        """Answer `prompt` under `system`, or raise a `ModelError`."""
        ...
