"""The pair log on disk: `pairs.jsonl`, one JSON line per pair, appended and never rewritten."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path

from voice_learner.core.pairs import Pair, PairFormatError, pair_from_line, pair_to_line


class JsonlPairLog:
    """A `PairLog` kept in one JSON-lines file.

    The file is read as bytes and split at the newline byte alone, each line decoded on its own.
    JSON leaves some characters Python counts as line breaks (U+2028, for one) unescaped, and
    `str.splitlines` would cut a pair in two at them; a whole-file decode would fail on one bad
    line and say nothing about where.

    A last line with no newline is a write that didn't finish, unless it reads as a whole pair.
    `read` skips an unfinished one, and the next `append` removes it before writing. That's the one
    change ever made to bytes already in the file.
    """

    def __init__(self, path: Path) -> None:
        """Keep pairs in the file at `path`, created on the first append."""
        self.path = path

    def read(self) -> list[Pair]:
        """Return every pair in the file once, in order, refusing a bad line by its number."""
        lines, tail = self._split()
        pairs: list[Pair] = []
        seen: set[str] = set()
        for number, raw in enumerate(lines, start=1):
            if raw.strip():
                pair = self._parse(raw, number)
                if pair.id not in seen:
                    seen.add(pair.id)
                    pairs.append(pair)
        finished = self._finished(tail)
        if finished is not None and finished.id not in seen:
            pairs.append(finished)
        return pairs

    def append(self, pairs: Iterable[Pair]) -> int:
        """Add the pairs not in the file already, and return how many were added."""
        lines, tail = self._split()
        known = set(self._ids(lines))
        finished = self._finished(tail)
        if finished is not None:
            known.add(finished.id)
        new: list[str] = []
        for pair in pairs:
            if pair.id not in known:
                known.add(pair.id)
                new.append(pair_to_line(pair))
        if not new:
            return 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if tail and finished is None:
            with self.path.open("r+b") as file:
                file.truncate(self.path.stat().st_size - len(tail))
            tail = b""
        with self.path.open("ab") as file:
            file.write((b"\n" if tail else b"") + "".join(f"{line}\n" for line in new).encode())
        return len(new)

    def _split(self) -> tuple[list[bytes], bytes]:
        """Return the file's finished lines, and whatever follows the last newline."""
        if not self.path.exists():
            return [], b""
        *lines, tail = self.path.read_bytes().split(b"\n")
        return lines, tail

    def _parse(self, raw: bytes, number: int) -> Pair:
        try:
            return pair_from_line(raw.decode("utf-8"))
        except UnicodeDecodeError as error:
            raise PairFormatError(f"{self.path.name}, line {number}: not valid UTF-8") from error
        except PairFormatError as error:
            raise PairFormatError(f"{self.path.name}, line {number}: {error}") from error

    @staticmethod
    def _finished(tail: bytes) -> Pair | None:
        """Return the pair a newline-less last line holds, or None for a write cut short."""
        if not tail.strip():
            return None
        try:
            return pair_from_line(tail.decode("utf-8"))
        except (UnicodeDecodeError, PairFormatError):
            return None

    @staticmethod
    def _ids(lines: list[bytes]) -> Iterator[str]:
        # Deduplicating needs only the ids; a line that can't be read is skipped here, and `read`
        # reports it.
        for raw in lines:
            try:
                record = json.loads(raw)
            except (ValueError, RecursionError):
                continue
            if isinstance(record, dict) and isinstance(record.get("id"), str):
                yield record["id"]
