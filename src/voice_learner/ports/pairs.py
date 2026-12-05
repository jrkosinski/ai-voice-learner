"""The pair log port: where a voice keeps its pairs."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol

from voice_learner.core.pairs import Pair


class PairLog(Protocol):
    """A voice's pairs, layer 1: appended to and read back, never rewritten."""

    def append(self, pairs: Iterable[Pair]) -> int:
        """Add the pairs not kept already, in order, and return how many were added."""
        ...

    def read(self) -> list[Pair]:
        """Return every pair kept, in the order they were added."""
        ...
