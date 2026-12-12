"""The judgment log port: where a voice keeps the model's verdicts on its texts."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol

from voice_learner.core.judging import Judgment


class JudgmentLog(Protocol):
    """A voice's judgments: appended to and read back, never rewritten."""

    def append(self, judgments: Iterable[Judgment]) -> int:
        """Add the judgments not kept already, in order, and return how many were added."""
        ...

    def read(self) -> list[Judgment]:
        """Return every judgment kept, in the order they were added."""
        ...
