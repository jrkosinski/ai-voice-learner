"""The graduation log on disk: `graduations.jsonl`, what became of each candidate, in order."""

from __future__ import annotations

from pathlib import Path

from voice_learner.adapters.json_lines import JsonLines
from voice_learner.core.graduation import (
    Graduation,
    GraduationFormatError,
    graduation_from_line,
    graduation_to_line,
)


class JsonlGraduationLog(JsonLines[Graduation]):
    """A `GraduationLog` kept in one JSON-lines file, as `JsonLines` keeps records."""

    def __init__(self, path: Path) -> None:
        """Keep graduations in the file at `path`, created on the first append."""
        super().__init__(
            path, parse=graduation_from_line, write=graduation_to_line, error=GraduationFormatError
        )
