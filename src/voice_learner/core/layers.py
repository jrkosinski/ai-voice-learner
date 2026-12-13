"""Layers 2 and 3 as the person edits them: what they changed since the system last saved them.

The system saves the rules (layer 2) and the essence (layer 3) whole, and keeps a copy of what it
saved (`VoiceStore.written_rules`). What differs between that copy and the document as read is the
person's. Each section they edited, added or took out is a pair (`Channel.LAYER_EDIT`), whole, its
context naming the layer and the section; the system's own changes in memory on top of the read
aren't theirs.

A section the person edited or added is pinned, the sign that it's theirs: the system doesn't
change a pinned rule's bans (`voice_learner.core.graduation`). A section with `pinned = false` is
one they handed back, and an edit doesn't pin it. A pin they took off is written as
`pinned = false` in its place, and stays off. A section that ends inside an open code block can't
take either.

With no copy, the system has never saved the document, and all of it is the person's: every
section is pinned, but those they marked `pinned = false`, and nothing is recorded, as there's no
before to compare with.

Sections are matched by title, and the preamble isn't compared. A heading's number doesn't count as
an edit, and neither do line endings or the white space at the ends of lines.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime

from voice_learner.core.documents import (
    ClaimData,
    Document,
    RuleData,
    VoiceFormatError,
    parse_essence,
    parse_rules,
)
from voice_learner.core.pairs import Channel, Context, Pair

RULES = "2"
ESSENCE = "3"


@dataclass(frozen=True, slots=True)
class Noticed[D]:
    """The person's edits to a document: the document with them pinned, the pairs, what was pinned.

    `pinned` holds the titles pinned now, not those pinned already or handed back.
    """

    document: Document[D]
    pairs: tuple[Pair, ...] = ()
    pinned: tuple[str, ...] = ()


def notice_rules(
    rules: Document[RuleData], written: str | None, *, now: datetime
) -> Noticed[RuleData]:
    """The person's edits to the rules since the system saved `written`, and the rules pinned."""
    return _notice(
        rules, written, parse_rules, RULES, now, lambda data, to: replace(data, pinned=to)
    )


def notice_essence(
    essence: Document[ClaimData], written: str | None, *, now: datetime
) -> Noticed[ClaimData]:
    """The person's edits to the essence since the system saved `written`, and the claims pinned."""
    return _notice(
        essence, written, parse_essence, ESSENCE, now, lambda data, to: replace(data, pinned=to)
    )


def edited(document: Document[RuleData] | Document[ClaimData], written: str | None) -> bool:
    """Whether the document as read isn't what the system last saved, or the system never has."""
    return written is None or written != document.source


def _notice[D: (RuleData, ClaimData)](
    document: Document[D],
    written: str | None,
    parse: Callable[[str], Document[D]],
    layer: str,
    now: datetime,
    pin: Callable[[D, bool], D],
) -> Noticed[D]:
    """Compare the document as read with the copy, record what changed, and pin what's theirs.

    A copy that can't be read as the document raises VoiceFormatError.
    """
    if written is not None and written == document.source:
        return Noticed(document)
    current = parse(document.source)
    if written is None:
        return _pinned(document, {section.title: True for section in current.sections}, (), pin)
    before = {section.title: section for section in parse(written).sections}
    titles = {section.title for section in current.sections}
    pairs: list[Pair] = []
    pins: dict[str, bool] = {}
    for section in current.sections:
        was = before.get(section.title)
        if was is not None and _body(was.text) == _body(section.text):
            continue
        pairs.append(
            _pair(was.text if was is not None else "", section.text, layer, section.title, now)
        )
        pins[section.title] = was is None or was.data.pinned is not True
    for title, was in before.items():
        if title not in titles:
            pairs.append(_pair(was.text, "", layer, title, now))
    return _pinned(document, pins, tuple(pairs), pin)


def _pinned[D: (RuleData, ClaimData)](
    document: Document[D],
    pins: dict[str, bool],
    pairs: tuple[Pair, ...],
    pin: Callable[[D, bool], D],
) -> Noticed[D]:
    """Pin each section named True, and write a pin taken off as False, where neither is set.

    A section whose `pinned` is set, in the document as the system changed it, is left as it is.
    """
    done: list[str] = []
    for title, to in pins.items():
        data = document.section(title).data
        if data.pinned is not None:
            continue
        try:
            document = document.with_data(title, pin(data, to))
        except VoiceFormatError:
            continue
        if to:
            done.append(title)
    return Noticed(document, pairs, tuple(done))


def _pair(before: str, after: str, layer: str, title: str, now: datetime) -> Pair:
    context = Context({"layer": layer, "section": title})
    return Pair(before, after, Channel.LAYER_EDIT, now, context)


def _body(text: str) -> str:
    """A section's text as compared: its heading line dropped, and no white space ending a line."""
    lines = text.replace("\r\n", "\n").split("\n")[1:]
    return "\n".join(line.rstrip() for line in lines).strip("\n")
