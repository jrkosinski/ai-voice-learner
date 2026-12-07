"""The question log port: where a voice keeps the questions it asked and their answers."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol

from voice_learner.core.questions import Answer, Question


class QuestionLog(Protocol):
    """A voice's questions and answers: appended to and read back, never rewritten."""

    def append(self, entries: Iterable[Question | Answer]) -> int:
        """Add the entries not kept already, in order, and return how many were added."""
        ...

    def read(self) -> list[Question | Answer]:
        """Return every entry kept, in the order they were added."""
        ...
