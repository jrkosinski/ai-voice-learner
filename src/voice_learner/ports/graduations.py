"""The graduation log port: where a voice keeps what became of its candidates."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol

from voice_learner.core.graduation import Graduation


class GraduationLog(Protocol):
    """A voice's graduations, vetoes and removals: appended to and read back, never rewritten."""

    def append(self, records: Iterable[Graduation]) -> int:
        """Add the records not kept already, in order, and return how many were added."""
        ...

    def read(self) -> list[Graduation]:
        """Return every record kept, in the order they were added."""
        ...
