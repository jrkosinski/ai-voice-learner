"""Learning, its first step: a person's edits recorded as pairs in the voice's full record.

Two ways in. A file the system drafted or rewrote has a baseline beside it; `learn_from_file` splits
the change from the baseline to the file as it stands into hunks and records each as a pair. It then
moves the baseline on to the text it read, written beside the file without touching it: the next
learn records only what changed since. Edits made anywhere else come as two texts to
`learn_from_texts`, which records their hunks the same way. A reason, when the person gives one,
goes with every pair of the learn.

A pair holds one paragraph before and after; a paragraph cut has nothing after, and one added has
nothing before. A pair from a file says whether its before was the model's text or the person's
own, from an earlier learn. The record keeps every pair once, however often it's seen. What the
pairs teach is the learner's to work out; recording them needs no model.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime

from voice_learner.core.baselines import BaselineFormatError
from voice_learner.core.hunks import hunks
from voice_learner.core.pairs import Channel, Context, Pair, Reason
from voice_learner.core.writing import WritingError
from voice_learner.ports.pairs import PairLog
from voice_learner.ports.workspace import Workspace


class LearningError(Exception):
    """A learn that was refused or failed, and why; the message says if pairs were recorded."""


@dataclass(frozen=True, slots=True)
class Learned:
    """The pairs a learn found, and how many of them the record didn't hold already."""

    pairs: tuple[Pair, ...]
    added: int


def learn_from_file(
    document: str,
    *,
    workspace: Workspace,
    log: PairLog,
    now: datetime,
    reason: Reason | None = None,
) -> Learned:
    """Record the person's edits to a document since its baseline, then move the baseline on."""
    _check_time(now)
    document = _normal(document)
    try:
        workspace.check(document)
        baseline = workspace.baseline(document)
        if baseline is None:
            raise LearningError(
                f"{document} has no baseline: the system didn't write it, and there's nothing to "
                "learn from"
            )
        current = workspace.read(document)
    except (WritingError, BaselineFormatError) as error:
        raise LearningError(str(error)) from error
    context = {
        "document": document,
        "kind": baseline.kind.value,
        "voice": baseline.voice,
        "model": baseline.model,
        "before_by": "model" if baseline.learned_at is None else "person",
    }
    learned = _record(baseline.text, current, Channel.FILE_EDIT, log, now, context, reason)
    if current != baseline.text:
        try:
            workspace.keep_baseline(document, replace(baseline, text=current, learned_at=now))
        except OSError as error:
            message = f"the pairs are recorded; the baseline couldn't be moved on: {error.strerror}"
            raise LearningError(message) from error
    return learned


def learn_from_texts(
    before: str,
    after: str,
    *,
    log: PairLog,
    now: datetime,
    context: Mapping[str, str] | None = None,
    reason: Reason | None = None,
) -> Learned:
    """Record the edits from one text to another, made anywhere."""
    _check_time(now)
    return _record(before, after, Channel.BEFORE_AFTER, log, now, context or {}, reason)


def _record(
    before: str,
    after: str,
    channel: Channel,
    log: PairLog,
    now: datetime,
    context: Mapping[str, str],
    reason: Reason | None,
) -> Learned:
    pairs = tuple(
        Pair(hunk.before, hunk.after, channel, now, Context(context), reason)
        for hunk in hunks(before, after)
    )
    try:
        added = log.append(pairs) if pairs else 0
    except OSError as error:
        raise LearningError(f"the pairs can't be recorded: {error.strerror}") from error
    return Learned(pairs=pairs, added=added)


def _normal(document: str) -> str:
    """A document's path spelled one way: no `.`, no `..` that can be resolved, no doubled slash."""
    parts: list[str] = []
    for part in document.split("/"):
        if part in ("", "."):
            continue
        if part == ".." and parts and parts[-1] != "..":
            parts.pop()
        else:
            parts.append(part)
    return "/".join(parts) or "."


def _check_time(now: datetime) -> None:
    if now.utcoffset() is None:
        raise LearningError("the time needs a time zone")
