"""The preference log port: where a voice keeps what its edits given no reason show."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol

from voice_learner.core.preferences import Inference


class PreferenceLog(Protocol):
    """What the model said the edits show: appended to and read back, never rewritten."""

    def append(self, inferences: Iterable[Inference]) -> int:
        """Add the inferences not kept already, in order, and return how many were added."""
        ...

    def read(self) -> list[Inference]:
        """Return every inference kept, in the order they were added."""
        ...
