"""The judgment log on disk: `judgments.jsonl`, the model's verdicts appended in order."""

from __future__ import annotations

from pathlib import Path

from voice_learner.adapters.json_lines import JsonLines
from voice_learner.core.judging import (
    Judgment,
    JudgmentFormatError,
    judgment_from_line,
    judgment_to_line,
)


class JsonlJudgmentLog(JsonLines[Judgment]):
    """A `JudgmentLog` kept in one JSON-lines file, as `JsonLines` keeps records."""

    def __init__(self, path: Path) -> None:
        """Keep judgments in the file at `path`, created on the first append."""
        super().__init__(
            path, parse=judgment_from_line, write=judgment_to_line, error=JudgmentFormatError
        )
