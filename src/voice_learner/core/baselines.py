"""Baselines: what the model wrote into a document, kept so a person's edits can be learned from.

A baseline is written when a draft or a rewrite goes into a document: the text the model wrote,
what it started from (the request, or the person's original text), the voice, the model and the
time. Learning later diffs the document as the person left it against the baseline's text; the
difference is the person's edit. A learn then moves the baseline's text on to the document as it
stands, the rest kept: the next learn records only what changed since.

A baseline is a JSON object with a format version, read strictly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

FORMAT_VERSION = 1
FIELDS = frozenset({"v", "kind", "voice", "model", "created_at", "source", "text"})
OPTIONAL = frozenset({"learned_at"})


class BaselineFormatError(ValueError):
    """A baseline that can't be read, and why."""


class Kind(StrEnum):
    """What the model was asked to do."""

    DRAFT = "draft"
    REWRITE = "rewrite"


@dataclass(frozen=True, slots=True)
class Baseline:
    """What the model wrote into a document, or the person's version once a learn moved it on.

    `source` is the request for a draft, and the person's original text for a rewrite.
    `learned_at` is when a learn last moved the text on: None while the text is the model's.
    """

    kind: Kind
    voice: str
    model: str
    created_at: datetime
    source: str
    text: str
    learned_at: datetime | None = None

    def __post_init__(self) -> None:
        """Refuse values that couldn't be written and read back; keep the time in UTC."""
        try:
            object.__setattr__(self, "kind", Kind(self.kind))
        except ValueError as error:
            raise ValueError(f"unknown kind {self.kind!r}") from error
        for name in ("voice", "model"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be text with a character in it")
        if not isinstance(self.source, str) or not isinstance(self.text, str):
            raise ValueError("source and text must be text")
        for name in ("voice", "model", "source", "text"):
            try:
                getattr(self, name).encode("utf-8")
            except UnicodeEncodeError as error:
                raise ValueError(f"{name} isn't valid Unicode text: {error.reason}") from error
        if not isinstance(self.created_at, datetime) or self.created_at.utcoffset() is None:
            raise ValueError("created_at must be a datetime with a time zone")
        try:
            object.__setattr__(self, "created_at", self.created_at.astimezone(UTC))
        except OverflowError as error:
            raise ValueError("created_at is out of range once it's in UTC") from error
        if self.learned_at is not None:
            if not isinstance(self.learned_at, datetime) or self.learned_at.utcoffset() is None:
                raise ValueError("learned_at must be a datetime with a time zone")
            try:
                object.__setattr__(self, "learned_at", self.learned_at.astimezone(UTC))
            except OverflowError as error:
                raise ValueError("learned_at is out of range once it's in UTC") from error


def baseline_to_json(baseline: Baseline) -> str:
    """Write a baseline as a JSON document, readable by eye."""
    record: dict[str, Any] = {
        "v": FORMAT_VERSION,
        "kind": baseline.kind.value,
        "voice": baseline.voice,
        "model": baseline.model,
        "created_at": baseline.created_at.isoformat(),
        "source": baseline.source,
        "text": baseline.text,
    }
    if baseline.learned_at is not None:
        record["learned_at"] = baseline.learned_at.isoformat()
    return json.dumps(record, ensure_ascii=False, indent=2) + "\n"


def baseline_from_json(text: str) -> Baseline:
    """Read a baseline, refusing anything that isn't one as written."""
    try:
        record = json.loads(text)
    except (ValueError, RecursionError) as error:
        detail = error.msg if isinstance(error, json.JSONDecodeError) else str(error)
        raise BaselineFormatError(f"not valid JSON: {detail}") from error
    if not isinstance(record, dict):
        raise BaselineFormatError("a baseline is a JSON object")
    version = record.get("v")
    if type(version) is not int or version != FORMAT_VERSION:
        raise BaselineFormatError(
            f"format version {version!r} isn't one this reads ({FORMAT_VERSION})"
        )
    unknown = sorted(set(record) - FIELDS - OPTIONAL)
    if unknown:
        raise BaselineFormatError(f"unknown field {unknown[0]!r}")
    for name in sorted(FIELDS - {"v"}):
        if not isinstance(record.get(name), str):
            raise BaselineFormatError(f"field {name!r} must be text")
    created_at = _time(record, "created_at")
    learned_at = _time(record, "learned_at") if "learned_at" in record else None
    try:
        return Baseline(
            kind=record["kind"],
            voice=record["voice"],
            model=record["model"],
            created_at=created_at,
            source=record["source"],
            text=record["text"],
            learned_at=learned_at,
        )
    except ValueError as error:
        raise BaselineFormatError(str(error)) from error


def _time(record: dict[str, Any], name: str) -> datetime:
    value = record[name]
    if not isinstance(value, str):
        raise BaselineFormatError(f"field {name!r} must be text")
    try:
        return datetime.fromisoformat(value)
    except ValueError as error:
        raise BaselineFormatError(f"{name} {value!r} isn't an ISO time") from error
