"""Pairs: corrections kept as a before and an after, the record a voice learns from (layer 1).

A pair is what someone changed, kept whole: the text before, the text after, the channel it came
through, the context it was made in, the reason if one was given, and when it was recorded. Its id
comes from the correction (everything but the time), and the same correction seen twice is one
pair.

Each pair is one line in `pairs.jsonl`: a JSON object with a format version. Reading a line is
strict. An unknown field, a version this code doesn't read, a malformed value, or text that no
longer matches the id is refused; layer 1 is a record, and a pair edited by hand isn't the
correction that was made.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

FORMAT_VERSION = 1
ID_LENGTH = 16
TAG = re.compile(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*")

REQUIRED_FIELDS = frozenset({"v", "id", "recorded_at", "channel", "before", "after"})
OPTIONAL_FIELDS = frozenset({"context", "reason"})
REASON_FIELDS = frozenset({"text", "tags"})


class PairFormatError(ValueError):
    """A line that can't be read as a pair, and why."""


class Channel(StrEnum):
    """How a correction came in.

    `LAYER_EDIT` is the person's edit to the voice's own rules or essence, a section at a time
    (`voice_learner.core.layers`); the learner doesn't learn from it.
    """

    FILE_EDIT = "file_edit"
    BEFORE_AFTER = "before_after"
    INSTRUCTION = "instruction"
    PICK = "pick"
    REGENERATE = "regenerate"
    LAYER_EDIT = "layer_edit"


class Context(Mapping[str, str]):
    """A pair's context: names mapped to text, sorted, read-only, hashable and picklable."""

    __slots__ = ("_items",)

    def __init__(self, items: Mapping[str, str] | None = None) -> None:
        """Keep a sorted copy of `items`."""
        self._items: dict[str, str] = dict(sorted((items or {}).items()))

    def __getitem__(self, key: str) -> str:
        """Return the text for a name."""
        return self._items[key]

    def __iter__(self) -> Iterator[str]:
        """Iterate over the names, in order."""
        return iter(self._items)

    def __len__(self) -> int:
        """Return how many names there are."""
        return len(self._items)

    def __hash__(self) -> int:
        """Hash the items, like a frozen dict would."""
        return hash(tuple(self._items.items()))

    def __repr__(self) -> str:
        """Show the items."""
        return f"Context({self._items!r})"


def _check_text(value: str, what: str) -> None:
    """Refuse text that can't be written as UTF-8: a lone surrogate, half an emoji."""
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ValueError(f"{what} isn't valid Unicode text: {error.reason}") from error


@dataclass(frozen=True, slots=True)
class Reason:
    """Why a correction was made: in words, as tags, or both.

    Tags are lowercase words joined by single hyphens: `tone`, `word-choice`, `this-once`.
    """

    text: str | None = None
    tags: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        """Trim the text, and refuse an empty reason, a bad tag or a value of the wrong kind."""
        if self.text is not None:
            if not isinstance(self.text, str):
                raise ValueError("reason text must be text")
            _check_text(self.text, "reason text")
        text = self.text.strip() if self.text is not None else None
        object.__setattr__(self, "text", text or None)
        given: object = self.tags
        if isinstance(given, str):
            raise ValueError("tags must be a set of tags, not one string")
        object.__setattr__(self, "tags", frozenset(self.tags))
        bad = sorted(
            (tag for tag in self.tags if not isinstance(tag, str) or not TAG.fullmatch(tag)),
            key=str,
        )
        if bad:
            raise ValueError(f"badly formed tag {bad[0]!r}: use lowercase words and single hyphens")
        if self.text is None and not self.tags:
            raise ValueError("a reason needs text, tags or both")


@dataclass(frozen=True, slots=True)
class Pair:
    """One correction: the text before and after, and what's known about it."""

    before: str
    after: str
    channel: Channel
    recorded_at: datetime
    context: Mapping[str, str] = field(default_factory=Context)
    reason: Reason | None = None

    def __post_init__(self) -> None:
        """Refuse a pair that changed nothing or holds bad values; keep the time in UTC."""
        if not isinstance(self.before, str) or not isinstance(self.after, str):
            raise ValueError("before and after must be text")
        _check_text(self.before, "before")
        _check_text(self.after, "after")
        if self.before == self.after:
            raise ValueError("before and after are the same: nothing changed")
        if not isinstance(self.recorded_at, datetime):
            raise ValueError("recorded_at must be a datetime")
        if self.recorded_at.utcoffset() is None:
            raise ValueError("recorded_at needs a time zone")
        try:
            object.__setattr__(self, "recorded_at", self.recorded_at.astimezone(UTC))
        except OverflowError as error:
            raise ValueError("recorded_at is out of range once it's in UTC") from error
        object.__setattr__(self, "channel", Channel(self.channel))
        for key, value in dict(self.context).items():
            if not isinstance(key, str) or not key or not isinstance(value, str):
                raise ValueError("context maps names to text, and every name needs a character")
            _check_text(key, "a context name")
            _check_text(value, "a context value")
        object.__setattr__(self, "context", Context(self.context))

    @property
    def id(self) -> str:
        """The pair's id: a hash of the correction, the same however often it's seen."""
        correction = _content(self)
        del correction["recorded_at"]
        canonical = json.dumps(correction, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode()).hexdigest()[:ID_LENGTH]


def _content(pair: Pair) -> dict[str, Any]:
    """Everything a pair says, in a form JSON can hold."""
    content: dict[str, Any] = {
        "recorded_at": pair.recorded_at.isoformat(),
        "channel": pair.channel.value,
        "context": dict(pair.context),
        "before": pair.before,
        "after": pair.after,
    }
    if pair.reason is not None:
        content["reason"] = reason_to_record(pair.reason)
    return content


def reason_to_record(reason: Reason) -> dict[str, Any]:
    """A reason in a form JSON can hold: its text, and its tags in order."""
    record: dict[str, Any] = {}
    if reason.text is not None:
        record["text"] = reason.text
    if reason.tags:
        record["tags"] = sorted(reason.tags)
    return record


def pair_to_line(pair: Pair) -> str:
    """Write a pair as one line of pairs.jsonl, with no newline at the end."""
    record = {"v": FORMAT_VERSION, "id": pair.id, **_content(pair)}
    if not record["context"]:
        del record["context"]
    return json.dumps(record, ensure_ascii=False)


def pair_from_line(line: str) -> Pair:
    """Read one line of pairs.jsonl, refusing anything that isn't a pair as written."""
    try:
        record = json.loads(line)
    except (ValueError, RecursionError) as error:
        detail = error.msg if isinstance(error, json.JSONDecodeError) else str(error)
        raise PairFormatError(f"not valid JSON: {detail}") from error
    if not isinstance(record, dict):
        raise PairFormatError("a pair is a JSON object")
    version = record.get("v")
    if type(version) is not int or version != FORMAT_VERSION:
        raise PairFormatError(f"format version {version!r} isn't one this reads ({FORMAT_VERSION})")
    unknown = sorted(set(record) - REQUIRED_FIELDS - OPTIONAL_FIELDS)
    if unknown:
        raise PairFormatError(f"unknown field {unknown[0]!r}")
    missing = sorted(REQUIRED_FIELDS - set(record))
    if missing:
        raise PairFormatError(f"missing field {missing[0]!r}")
    for name in ("before", "after", "channel", "recorded_at", "id"):
        if not isinstance(record[name], str):
            raise PairFormatError(f"field {name!r} must be text")
    try:
        channel = Channel(record["channel"])
    except ValueError as error:
        raise PairFormatError(f"unknown channel {record['channel']!r}") from error
    try:
        recorded_at = datetime.fromisoformat(record["recorded_at"])
    except ValueError as error:
        raise PairFormatError(f"recorded_at {record['recorded_at']!r} isn't an ISO time") from error
    try:
        pair = Pair(
            before=record["before"],
            after=record["after"],
            channel=channel,
            recorded_at=recorded_at,
            context=_context_from(record.get("context", {})),
            reason=reason_from_record(record.get("reason")),
        )
    except PairFormatError:
        raise
    except ValueError as error:
        raise PairFormatError(str(error)) from error
    if record["id"] != pair.id:
        raise PairFormatError(
            f"id {record['id']!r} doesn't match the pair's content ({pair.id}): "
            "a pair is a record, and isn't edited by hand"
        )
    return pair


def _context_from(value: object) -> dict[str, str]:
    if not isinstance(value, dict):
        raise PairFormatError("context must be an object mapping names to text")
    return value


def reason_from_record(value: object) -> Reason | None:
    """Read a reason as `reason_to_record` writes it, or None for none."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise PairFormatError("reason must be an object")
    unknown = sorted(set(value) - REASON_FIELDS)
    if unknown:
        raise PairFormatError(f"unknown field {unknown[0]!r} in reason")
    text = value.get("text")
    tags = value.get("tags", [])
    if text is not None and not isinstance(text, str):
        raise PairFormatError("reason text must be text")
    if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
        raise PairFormatError("reason tags must be a list of text")
    return Reason(text=text, tags=frozenset(tags))
