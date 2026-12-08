"""Questions: what the learner asks the person when it can't tell what an edit meant, and answers.

Two things file a question. An edit with no reason whose after breaks a rule its before kept, by
what `check` finds: is the rule wrong, or did it hold except this once? And a reason the model
can't place as a one-off or as always, with the question the model wrote. The pairs a question is
about wait for its answer before the learner learns from them. The answer is a reason, read as a
learn's reason is, and kept with the question.

Questions and answers are kept in `questions.jsonl`, one JSON object a line, appended and never
rewritten. A question's id comes from what it asks and about which pairs, and an answer's from its
question and what it says; learning takes one answer to a question. Reading a line is strict, as
reading a pair is.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from voice_learner.core.checks import Finding, check
from voice_learner.core.pairs import (
    ID_LENGTH,
    PairFormatError,
    Reason,
    reason_from_record,
    reason_to_record,
)
from voice_learner.core.reasons import Reading
from voice_learner.core.voice import Voice

FORMAT_VERSION = 1
QUESTION_FIELDS = frozenset({"v", "kind", "id", "text", "pairs", "asked_at", "rule"})
ANSWER_FIELDS = frozenset({"v", "kind", "id", "question", "reason", "answered_at", "read_as"})


class QuestionFormatError(ValueError):
    """A line that can't be read as a question or an answer, and why."""


def _hash(content: object) -> str:
    canonical = json.dumps(content, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()[:ID_LENGTH]


def _utc(when: datetime, what: str) -> datetime:
    if not isinstance(when, datetime) or when.utcoffset() is None:
        raise ValueError(f"{what} needs a time zone")
    try:
        return when.astimezone(UTC)
    except OverflowError as error:
        raise ValueError(f"{what} is out of range once it's in UTC") from error


@dataclass(frozen=True, slots=True)
class Question:
    """A question for the person: what it asks, about which pairs, and the rule broken, if one."""

    text: str
    pairs: tuple[str, ...]
    asked_at: datetime
    rule: str | None = None

    def __post_init__(self) -> None:
        """Refuse a question with nothing to ask or no pairs, and keep the time in UTC."""
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("a question needs text")
        if not isinstance(self.pairs, tuple) or not self.pairs:
            raise ValueError("a question is about pairs, one at least")
        if not all(isinstance(pair, str) for pair in self.pairs):
            raise ValueError("pairs are named by their ids")
        if self.rule is not None and not isinstance(self.rule, str):
            raise ValueError("rule must be a rule's title")
        object.__setattr__(self, "asked_at", _utc(self.asked_at, "asked_at"))

    @property
    def id(self) -> str:
        """The question's id: what it asks, about which pairs, the same whenever it's asked."""
        return _hash({"text": self.text, "pairs": list(self.pairs), "rule": self.rule})


@dataclass(frozen=True, slots=True)
class Answer:
    """The person's answer to a question: a reason, and how it was read, if the model read it."""

    question: str
    reason: Reason
    answered_at: datetime
    read_as: Reading | None = None

    def __post_init__(self) -> None:
        """Keep the time in UTC."""
        object.__setattr__(self, "answered_at", _utc(self.answered_at, "answered_at"))

    @property
    def id(self) -> str:
        """The answer's id: its question, what it says and how it was read, whenever it came."""
        read_as = self.read_as.value if self.read_as is not None else None
        reason = reason_to_record(self.reason)
        return _hash({"answers": self.question, "reason": reason, "read_as": read_as})


def broken_rules(voice: Voice, before: str, after: str) -> list[Finding]:
    """What `check` finds in the after that it didn't in the before, in the after's order.

    A find is known by the banned entry that found it: another form of the same word, or another
    match of the same pattern, is the same find.
    """
    kept = Counter((finding.rule, finding.entry) for finding in check(voice, before))
    broken: list[Finding] = []
    for finding in check(voice, after):
        key = (finding.rule, finding.entry)
        if kept[key]:
            kept[key] -= 1
        else:
            broken.append(finding)
    return broken


def entry_to_line(entry: Question | Answer) -> str:
    """Write a question or an answer as one line of questions.jsonl, with no newline at the end."""
    record: dict[str, Any]
    if isinstance(entry, Question):
        record = {
            "v": FORMAT_VERSION,
            "kind": "question",
            "id": entry.id,
            "text": entry.text,
            "pairs": list(entry.pairs),
            "asked_at": entry.asked_at.isoformat(),
        }
        if entry.rule is not None:
            record["rule"] = entry.rule
    else:
        record = {
            "v": FORMAT_VERSION,
            "kind": "answer",
            "id": entry.id,
            "question": entry.question,
            "reason": reason_to_record(entry.reason),
            "answered_at": entry.answered_at.isoformat(),
        }
        if entry.read_as is not None:
            record["read_as"] = entry.read_as.value
    return json.dumps(record, ensure_ascii=False)


def entry_from_line(line: str) -> Question | Answer:
    """Read one line of questions.jsonl, refusing anything that isn't an entry as written."""
    try:
        record = json.loads(line)
    except (ValueError, RecursionError) as error:
        raise QuestionFormatError("not valid JSON") from error
    if not isinstance(record, dict):
        raise QuestionFormatError("an entry is a JSON object")
    version = record.get("v")
    if type(version) is not int or version != FORMAT_VERSION:
        raise QuestionFormatError(f"format version {version!r} isn't one this reads")
    kind = record.get("kind")
    if kind not in ("question", "answer"):
        raise QuestionFormatError(f"kind {kind!r} isn't a question or an answer")
    allowed = QUESTION_FIELDS if kind == "question" else ANSWER_FIELDS
    unknown = sorted(set(record) - allowed)
    if unknown:
        raise QuestionFormatError(f"unknown field {unknown[0]!r}")
    try:
        entry = _question(record) if kind == "question" else _answer(record)
    except QuestionFormatError:
        raise
    except ValueError as error:
        raise QuestionFormatError(str(error)) from error
    if record.get("id") != entry.id:
        raise QuestionFormatError(
            f"id {record.get('id')!r} doesn't match the entry ({entry.id}): it isn't edited by hand"
        )
    return entry


def _string(record: dict[str, Any], key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str):
        raise QuestionFormatError(f"field {key!r} must be text")
    return value


def _time(record: dict[str, Any], key: str) -> datetime:
    value = _string(record, key)
    try:
        return datetime.fromisoformat(value)
    except ValueError as error:
        raise QuestionFormatError(f"{key} {value!r} isn't an ISO time") from error


def _question(record: dict[str, Any]) -> Question:
    pairs = record.get("pairs")
    if not isinstance(pairs, list) or not pairs or not all(isinstance(p, str) for p in pairs):
        raise QuestionFormatError("pairs must be a list of pair ids, one at least")
    rule = record.get("rule")
    if rule is not None and not isinstance(rule, str):
        raise QuestionFormatError("rule must be a rule's title")
    return Question(_string(record, "text"), tuple(pairs), _time(record, "asked_at"), rule)


def _answer(record: dict[str, Any]) -> Answer:
    try:
        reason = reason_from_record(record.get("reason"))
    except PairFormatError as error:
        raise QuestionFormatError(str(error)) from error
    if reason is None:
        raise QuestionFormatError("an answer needs its reason")
    read_as = record.get("read_as")
    if read_as is not None and read_as not in {reading.value for reading in Reading}:
        raise QuestionFormatError(f"read_as {read_as!r} isn't a reading")
    return Answer(
        _string(record, "question"),
        reason,
        _time(record, "answered_at"),
        Reading(read_as) if read_as is not None else None,
    )
