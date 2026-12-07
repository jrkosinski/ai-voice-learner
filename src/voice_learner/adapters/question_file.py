"""The question log on disk: `questions.jsonl`, questions and answers appended in order."""

from __future__ import annotations

from pathlib import Path

from voice_learner.adapters.json_lines import JsonLines
from voice_learner.core.questions import (
    Answer,
    Question,
    QuestionFormatError,
    entry_from_line,
    entry_to_line,
)


class JsonlQuestionLog(JsonLines[Question | Answer]):
    """A `QuestionLog` kept in one JSON-lines file, as `JsonLines` keeps records."""

    def __init__(self, path: Path) -> None:
        """Keep questions and answers in the file at `path`, created on the first append."""
        super().__init__(
            path, parse=entry_from_line, write=entry_to_line, error=QuestionFormatError
        )
