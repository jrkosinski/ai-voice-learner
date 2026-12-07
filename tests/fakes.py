"""Stand-ins for the ports, for tests of code that uses them. Nothing here calls a model."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from voice_learner.core.baselines import Baseline
from voice_learner.core.writing import WritingError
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


@dataclass
class FakeWorkspace:
    """A `Workspace` held in dictionaries: document text by path, baselines by path.

    `during_call` lets a test change a document between the check and the write, the way a person
    saving while the model answers would. `read_only` names documents that can't be written.
    """

    files: dict[str, str] = field(default_factory=dict)
    baselines: dict[str, Baseline] = field(default_factory=dict)
    read_only: set[str] = field(default_factory=set)

    def check(self, document: str) -> None:
        """Refuse a document that can't be written."""
        if document.startswith(("../", "/")) or "/.voice/" in f"/{document}":
            raise WritingError(f"{document} is outside the workspace")
        if document in self.read_only:
            raise WritingError(f"{document} is read-only")

    def exists(self, document: str) -> bool:
        """Say whether the document is there."""
        return document in self.files

    def read(self, document: str) -> str:
        """Return the document's text, refusing one that isn't there."""
        if document not in self.files:
            raise WritingError(f"no file at {document}")
        return self.files[document]

    def baseline(self, document: str) -> Baseline | None:
        """Return the document's baseline, if it has one."""
        return self.baselines.get(document)

    def keep(
        self, document: str, baseline: Baseline, *, expected: str | None, replace: bool = False
    ) -> None:
        """Write the baseline's text to the document, and keep the baseline."""
        if document in self.baselines and not replace:
            raise WritingError(f"{document} has a baseline already")
        if self.files.get(document) != expected:
            raise WritingError(f"{document} changed while the model was answering")
        self.files[document] = baseline.text
        self.baselines[document] = baseline

    def keep_baseline(self, document: str, baseline: Baseline) -> None:
        """Keep a new baseline, leaving the document alone."""
        self.baselines[document] = baseline
