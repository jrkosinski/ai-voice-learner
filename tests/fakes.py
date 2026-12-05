"""Stand-ins for the ports, for tests of code that uses them. Nothing here calls a model."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from voice_learner.ports.model import Completion, Usage


@dataclass
class FakeModel:
    """A `Model` that answers from a script, and keeps every request it was given.

    `answers` is a list of texts, given out in order, or a function of the system prompt and the
    prompt. Running out of scripted answers is an error, the way an unexpected call should be.
    """

    answers: list[str] | Callable[[str, str], str] = field(default_factory=list)
    calls: list[tuple[str, str]] = field(default_factory=list)
    name: str = "fake-model"

    def __post_init__(self) -> None:
        """Work from a copy of the scripted answers, leaving the caller's list alone."""
        if isinstance(self.answers, list):
            self.answers = list(self.answers)

    def complete(self, *, system: str, prompt: str) -> Completion:
        """Answer the next scripted text, and record the request."""
        self.calls.append((system, prompt))
        if callable(self.answers):
            text = self.answers(system, prompt)
        elif self.answers:
            text = self.answers.pop(0)
        else:
            raise AssertionError(
                f"the fake model was asked more than it was scripted for: {prompt!r}"
            )
        return Completion(text=text, usage=Usage(), model=self.name)
