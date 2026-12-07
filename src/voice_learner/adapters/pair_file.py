"""The pair log on disk: `pairs.jsonl`, one JSON line per pair, appended and never rewritten."""

from __future__ import annotations

from pathlib import Path

from voice_learner.adapters.json_lines import JsonLines
from voice_learner.core.pairs import Pair, PairFormatError, pair_from_line, pair_to_line


class JsonlPairLog(JsonLines[Pair]):
    """A `PairLog` kept in one JSON-lines file, as `JsonLines` keeps records."""

    def __init__(self, path: Path) -> None:
        """Keep pairs in the file at `path`, created on the first append."""
        super().__init__(path, parse=pair_from_line, write=pair_to_line, error=PairFormatError)
