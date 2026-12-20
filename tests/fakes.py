"""Stand-ins for the ports, for tests of code that uses them. Nothing here calls a model."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from typing import Protocol

from voice_learner.core.baselines import Baseline
from voice_learner.core.documents import (
    ClaimData,
    Document,
    ReadOnlyError,
    RuleData,
    VoiceFormatError,
    parse_essence,
    parse_rules,
)
from voice_learner.core.evidence import Sample
from voice_learner.core.graduation import Graduation
from voice_learner.core.judging import Judgment
from voice_learner.core.pairs import Pair
from voice_learner.core.preferences import Inference
from voice_learner.core.questions import Answer, Question
from voice_learner.core.voice import Settings, Voice
from voice_learner.core.writing import WritingError
from voice_learner.ports.model import Completion, Usage

NO_PREFERENCES = '{"preferences": []}'
TITLES = re.compile(r"^- (.+)$", re.MULTILINE)


def verdicts(prompt: str, breaks: Callable[[str, str], bool] | bool = False) -> str:
    """A model's answer to a judging prompt: for each rule asked, whether each text breaks it.

    `breaks` is one verdict for everything, or a function of the text's tag (`before`, `after` or
    `text`) and the rule's title. Asked what edits show instead, the answer is no preference.
    """
    if '"preferences"' in prompt:
        return NO_PREFERENCES
    titles = TITLES.findall(prompt.rsplit("with these titles:", 1)[-1])
    said = breaks if callable(breaks) else (lambda _tag, _title: breaks)
    if "<before>" in prompt:
        return json.dumps(
            {
                title: {"before": said("before", title), "after": said("after", title)}
                for title in titles
            }
        )
    return json.dumps({title: said("text", title) for title in titles})


def judging(breaks: Callable[[str, str], bool] | bool = False) -> FakeModel:
    """A `FakeModel` that judges whatever it's asked, as `verdicts` answers."""
    return FakeModel(answers=lambda _system, prompt: verdicts(prompt, breaks))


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


class Kept(Protocol):
    """Anything a log keeps once by its id."""

    @property
    def id(self) -> str:
        """The record's id."""
        ...


@dataclass
class MemoryLog[T: Kept]:
    """A `PairLog` or a `QuestionLog` in a list: each record kept once, by its id."""

    items: list[T] = field(default_factory=list)

    def append(self, items: Iterable[T]) -> int:
        """Add the records not kept already, and return how many were added."""
        known = {item.id for item in self.items}
        new: list[T] = []
        for item in items:
            if item.id not in known:
                known.add(item.id)
                new.append(item)
        self.items += new
        return len(new)

    def read(self) -> list[T]:
        """Every record kept, in order."""
        return list(self.items)


def voice_of(rules: str = "", *, settings: Settings | None = None) -> Voice:
    """A voice with these rules, and empty otherwise."""
    return Voice(settings or Settings(name="mine"), parse_rules(rules), parse_essence(""), "")


@dataclass
class FakeVoiceStore:
    """A `VoiceStore` in memory: the voice, its records and samples, and the rules saved.

    Saving refuses rules that weren't read from the voice as it stands, as a folder refuses a file
    changed since it was read; `fail_save` makes it fail as a read-only one would. It keeps a copy
    of what it last wrote, the voice as given to begin with; with `first_sight`, it has written
    nothing yet.
    """

    voice: Voice = field(default_factory=voice_of)
    pairs: MemoryLog[Pair] = field(default_factory=MemoryLog)
    questions: MemoryLog[Question | Answer] = field(default_factory=MemoryLog)
    graduations: MemoryLog[Graduation] = field(default_factory=MemoryLog)
    judgments: MemoryLog[Judgment] = field(default_factory=MemoryLog)
    preferences: MemoryLog[Inference] = field(default_factory=MemoryLog)
    saved: list[str] = field(default_factory=list)
    fail_save: Exception | None = None
    writing: list[Sample] = field(default_factory=list)
    first_sight: bool = False
    written: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Take the voice as given for what the system last wrote, unless it's seen afresh."""
        if not self.first_sight:
            self.written = {"rules": self.voice.rules.source, "essence": self.voice.essence.source}

    def written_rules(self) -> str | None:
        """The rules as the system last wrote them."""
        return self.written.get("rules")

    def written_essence(self) -> str | None:
        """The essence as the system last wrote it."""
        return self.written.get("essence")

    def load(self) -> Voice:
        """The voice as it stands."""
        return self.voice

    def samples(self) -> list[Sample]:
        """The person's own writing."""
        return list(self.writing)

    def check_rules(self) -> None:
        """Refuse rules that can't be written, as a read-only file is."""
        if isinstance(self.fail_save, ReadOnlyError):
            raise self.fail_save

    def save_rules(self, rules: Document[RuleData]) -> Document[RuleData]:
        """Keep the rules, refusing ones read from rules since changed."""
        if self.fail_save is not None:
            raise self.fail_save
        if rules.source != self.voice.rules.source:
            raise VoiceFormatError("WritingStyle.md changed since it was read")
        saved = parse_rules(rules.render())
        self.voice = replace(self.voice, rules=saved)
        self.saved.append(saved.source)
        self.written["rules"] = saved.source
        return saved

    def save_essence(self, essence: Document[ClaimData]) -> Document[ClaimData]:
        """Keep the essence, refusing one read from an essence since changed."""
        if self.fail_save is not None:
            raise self.fail_save
        if essence.source != self.voice.essence.source:
            raise VoiceFormatError("Essence.md changed since it was read")
        saved = parse_essence(essence.render())
        self.voice = replace(self.voice, essence=saved)
        self.written["essence"] = saved.source
        return saved
