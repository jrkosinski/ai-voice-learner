"""The preference log on disk: `preferences.jsonl`, the model's inferences appended in order."""

from __future__ import annotations

from pathlib import Path

from voice_learner.adapters.json_lines import JsonLines
from voice_learner.core.preferences import (
    Inference,
    PreferenceFormatError,
    inference_from_line,
    inference_to_line,
)


class JsonlPreferenceLog(JsonLines[Inference]):
    """A `PreferenceLog` kept in one JSON-lines file, as `JsonLines` keeps records."""

    def __init__(self, path: Path) -> None:
        """Keep inferences in the file at `path`, created on the first append."""
        super().__init__(
            path, parse=inference_from_line, write=inference_to_line, error=PreferenceFormatError
        )
