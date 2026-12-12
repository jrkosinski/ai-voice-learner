"""The voice store port: where a voice's files are read from and written to."""

from __future__ import annotations

from typing import Protocol

from voice_learner.core.documents import ClaimData, Document, RuleData
from voice_learner.core.evidence import Sample
from voice_learner.core.voice import Voice
from voice_learner.ports.graduations import GraduationLog
from voice_learner.ports.judgments import JudgmentLog
from voice_learner.ports.pairs import PairLog
from voice_learner.ports.questions import QuestionLog


class VoiceStore(Protocol):
    """One voice's files: loaded whole, saved a document at a time, its records appended."""

    @property
    def pairs(self) -> PairLog:
        """The voice's pairs, layer 1."""
        ...

    @property
    def questions(self) -> QuestionLog:
        """The questions the voice asked about edits, and their answers."""
        ...

    @property
    def graduations(self) -> GraduationLog:
        """What became of the voice's candidates: graduated, vetoed, or taken out."""
        ...

    @property
    def judgments(self) -> JudgmentLog:
        """The model's verdicts on the voice's texts, for the rules code can't check."""
        ...

    def load(self) -> Voice:
        """Read the voice: settings, rules, essence and illustrative pairs."""
        ...

    def samples(self) -> list[Sample]:
        """The person's own writing, each sample with its name, in a fixed order."""
        ...

    def save_rules(self, rules: Document[RuleData]) -> Document[RuleData]:
        """Write the rules back, refusing if the file changed since they were read.

        Returns the rules as saved; the next change starts from them.
        """
        ...

    def save_essence(self, essence: Document[ClaimData]) -> Document[ClaimData]:
        """Write the essence back, refusing if the file changed since it was read.

        Returns the essence as saved; the next change starts from it.
        """
        ...
