"""Layers 2 and 3 as the person edits them: what they changed since the system last saved them.

The system saves the rules (layer 2) and the essence (layer 3) whole, and keeps a copy of what it
saved (`VoiceStore.written_rules`). What differs between that copy and the document as read is the
person's. Each section they edited, added or took out is a pair (`Channel.LAYER_EDIT`), whole, its
context naming the layer and the section; the system's own changes in memory on top of the read
aren't theirs. A section the person edited or added is pinned, the sign that it's theirs: the system
doesn't change a pinned rule's bans (`voice_learner.core.graduation`). A pin the person took off
stays off, and a section that ends inside an open code block can't take one.

With no copy, the system has never saved the document, and all of it is the person's: every
section is pinned, and nothing is recorded, as there's no before to compare with.

Sections are matched by title, and the preamble isn't compared. Line endings and the blank lines at
a section's end don't count as an edit.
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

    `pinned` holds the titles pinned now, not those pinned already.
    """

    document: Document[D]
    pairs: tuple[Pair, ...] = ()
    pinned: tuple[str, ...] = ()


def notice_rules(
    rules: Document[RuleData], written: str | None, *, now: datetime
) -> Noticed[RuleData]:
    """The person's edits to the rules since the system saved `written`, and the rules pinned."""
    return _notice(rules, written, parse_rules, RULES, now, lambda data: replace(data, pinned=True))


def notice_essence(
    essence: Document[ClaimData], written: str | None, *, now: datetime
) -> Noticed[ClaimData]:
    """The person's edits to the essence since the system saved `written`, and the claims pinned."""
    return _notice(
        essence, written, parse_essence, ESSENCE, now, lambda data: replace(data, pinned=True)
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
    pin: Callable[[D], D],
) -> Noticed[D]:
    """Compare the document as read with the copy, record what changed, and pin what's theirs.

    A copy that can't be read as the document raises VoiceFormatError.
    """
    if written is not None and written == document.source:
        return Noticed(document)
    current = parse(document.source)
    if written is None:
        return _pinned(document, [section.title for section in current.sections], (), pin)
    before = {section.title: section for section in parse(written).sections}
    titles = {section.title for section in current.sections}
    pairs: list[Pair] = []
    theirs: list[str] = []
    for section in current.sections:
        was = before.get(section.title)
        if was is not None and _plain(was.text) == _plain(section.text):
            continue
        pairs.append(
            _pair(was.text if was is not None else "", section.text, layer, section.title, now)
        )
        if was is None or not was.data.pinned:
            theirs.append(section.title)
    for title, was in before.items():
        if title not in titles:
            pairs.append(_pair(was.text, "", layer, title, now))
    return _pinned(document, theirs, tuple(pairs), pin)


def _pinned[D: (RuleData, ClaimData)](
    document: Document[D], titles: list[str], pairs: tuple[Pair, ...], pin: Callable[[D], D]
) -> Noticed[D]:
    """Pin each section named that isn't pinned already in the document as the system changed it."""
    done: list[str] = []
    for title in titles:
        data = document.section(title).data
        if data.pinned:
            continue
        try:
            document = document.with_data(title, pin(data))
        except VoiceFormatError:
            continue
        done.append(title)
    return Noticed(document, pairs, tuple(done))


def _pair(before: str, after: str, layer: str, title: str, now: datetime) -> Pair:
    context = Context({"layer": layer, "section": title})
    return Pair(before, after, Channel.LAYER_EDIT, now, context)


def _plain(text: str) -> str:
    """A section's text as compared: one kind of line ending, no blank lines at the end."""
    return text.replace("\r\n", "\n").rstrip()
