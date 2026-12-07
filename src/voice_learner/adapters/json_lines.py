"""Records on disk, one JSON object a line, appended and never rewritten: the pairs, the questions.

The file is read as bytes and split at the newline byte alone, each line decoded on its own. JSON
leaves some characters Python counts as line breaks (U+2028, for one) unescaped, and
`str.splitlines` would cut a record in two at them; a whole-file decode would fail on one bad line
and say nothing about where.

A last line with no newline is a write that didn't finish, unless it reads as a whole record.
`read` skips an unfinished one, and the next `append` removes it before writing. That's the one
change ever made to bytes already in the file.

Every record has an `id`, and each is kept once.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Protocol


class Identified(Protocol):
    """A record known by its id."""

    @property
    def id(self) -> str:
        """The record's id."""
        ...


class JsonLines[T: Identified]:
    """Records of one kind in a JSON-lines file, read and written by the core's functions.

    `parse` reads a line, raising `error` (a `ValueError`) for one it can't; `write` writes a record
    as a line with no newline at the end.
    """

    def __init__(
        self,
        path: Path,
        *,
        parse: Callable[[str], T],
        write: Callable[[T], str],
        error: type[ValueError],
    ) -> None:
        """Keep records in the file at `path`, created on the first append."""
        self.path = path
        self._parse_line = parse
        self._write = write
        self._error = error

    def read(self) -> list[T]:
        """Return every record in the file once, in order, refusing a bad line by its number."""
        lines, tail = self._split()
        records: list[T] = []
        seen: set[str] = set()
        for number, raw in enumerate(lines, start=1):
            if raw.strip():
                record = self._parse(raw, number)
                if record.id not in seen:
                    seen.add(record.id)
                    records.append(record)
        finished = self._finished(tail)
        if finished is not None and finished.id not in seen:
            records.append(finished)
        return records

    def append(self, records: Iterable[T]) -> int:
        """Add the records not in the file already, and return how many were added."""
        lines, tail = self._split()
        known = set(self._ids(lines))
        finished = self._finished(tail)
        if finished is not None:
            known.add(finished.id)
        new: list[str] = []
        for record in records:
            if record.id not in known:
                known.add(record.id)
                new.append(self._write(record))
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

    def _parse(self, raw: bytes, number: int) -> T:
        try:
            return self._parse_line(raw.decode("utf-8"))
        except UnicodeDecodeError as error:
            raise self._error(f"{self.path.name}, line {number}: not valid UTF-8") from error
        except self._error as error:
            raise self._error(f"{self.path.name}, line {number}: {error}") from error

    def _finished(self, tail: bytes) -> T | None:
        """Return the record a newline-less last line holds, or None for a write cut short."""
        if not tail.strip():
            return None
        try:
            return self._parse_line(tail.decode("utf-8"))
        except (UnicodeDecodeError, self._error):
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
