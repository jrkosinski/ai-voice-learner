"""Where the evals' models run: on the Claude subscription through Claude Code, or on an API key."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from voice_learner.adapters.claude import DEFAULT_EFFORT, DEFAULT_MODEL, ClaudeModel
from voice_learner.adapters.claude_code import ClaudeCodeModel
from voice_learner.core.voice import Settings
from voice_learner.ports.model import Model


@dataclass(frozen=True, slots=True)
class Backend:
    """A model by name, at the default model's default effort; a voice's model from its settings."""

    by_name: Callable[[str], Model]
    for_voice: Callable[[Settings], Model]


def _claude(name: str) -> Model:
    return ClaudeModel(model=name, effort=DEFAULT_EFFORT if name == DEFAULT_MODEL else None)


def _claude_code(name: str) -> Model:
    return ClaudeCodeModel(model=name, effort=DEFAULT_EFFORT if name == DEFAULT_MODEL else None)


# Looked up when called, never bound at import: a test can stand a model in for either.
BACKENDS: dict[str, Backend] = {
    "subscription": Backend(_claude_code, lambda settings: ClaudeCodeModel.from_settings(settings)),
    "api": Backend(_claude, lambda settings: ClaudeModel.from_settings(settings)),
}
DEFAULT_BACKEND = "subscription"
