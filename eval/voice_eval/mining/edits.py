"""Sorting the changes between two versions of a document: the edits that only swap or cut words.

A writer editing a draft swaps words and cuts them; a model revising its own document adds
paragraphs, grows them by clauses, and rewrites them, and a document kept up to date has its facts
changed. The history mixes all three, and these rules keep the first kind.

Each version is split into prose paragraphs. Headings (ATX and setext), tables, code, comments and
front matter aren't prose; each list item is a paragraph of its own, in a quote or out of one. The
paragraphs are aligned, and a changed paragraph is kept when it's still recognizably the same
paragraph, it grew by no more than `GROWTH` words, and the words changed hold no fact: a number,
code, a link, a task's box, or a name. A name is a capitalized word that isn't a common one, in the
middle of a sentence (after a colon too); at a sentence's start, it's one the paragraph also has
in the middle of a sentence, or one swapped for another. Every other change is counted once, by
why it was dropped: added, cut, moved, rewritten, grown, or a fact.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher

# How alike a paragraph's words must stay to count as the same paragraph, edited.
MIN_SIMILARITY = 0.5
# How many more words an edit may add than it removes: a swap adds about what it takes away.
GROWTH = 2

FENCE = re.compile(r"\s*(`{3,}|~{3,})")
QUOTE = re.compile(r"\s*(?:>\s?)+")
ITEM = re.compile(r"\s*(?:[-*+]|\d+[.)])\s+")
HEADING = re.compile(r"\s*#{1,6}(?:\s|$)")
UNDERLINE = re.compile(r"\s*(?:=+|-+)\s*")
DELIMITER = re.compile(r"\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)+\|?\s*")
# A task list's box, ticked or not, split into words.
CHECKBOX = frozenset({"[", "]", "[x]", "[]"})
# Words that start sentences without being names.
COMMON = frozenset(
    word
    for line in (
        "a an the this that these those it its we our us you your they their them he his him",
        "she her i my me and but or nor so yet for if when while as because since though",
        "although then than also in on at by to of from with without into onto over under after",
        "before about across around through each every all some any no not none most many much",
        "more less few one two first next last there here what which who whom whose why how",
        "where is are was were be been being have has had do does did will would can could",
        "should may might must",
    )
    for word in line.split()
)


@dataclass(frozen=True, slots=True)
class Change:
    """A paragraph before an edit and after it."""

    before: str
    after: str


@dataclass(slots=True)
class Changes:
    """The edits kept, and how many changes were dropped, by why."""

    kept: list[Change] = field(default_factory=list)
    added: int = 0
    cut: int = 0
    moved: int = 0
    rewritten: int = 0
    grown: int = 0
    content: int = 0


def paragraphs(text: str) -> list[str]:
    """The text's prose paragraphs, each on one line, in order."""
    found: list[str] = []
    current: list[str] = []
    closing: str | None = (
        None  # what ends the block being skipped: a fence, a comment, front matter
    )
    table = False

    def close() -> None:
        if current:
            found.append(" ".join(current))
            current.clear()

    lines = text.splitlines()
    if lines and lines[0].strip() == "---":
        closing = "front matter"
    for number, raw in enumerate(lines):
        line = QUOTE.sub("", raw, count=1) if QUOTE.match(raw) else raw
        stripped = line.strip()
        if closing is not None:
            if number > 0 and _closes(closing, stripped):
                closing = None
            continue
        if table:
            table = bool(stripped)
            continue
        opened = FENCE.match(line)
        if opened:
            close()
            closing = opened.group(1)
            continue
        if stripped.startswith("<!--"):
            close()
            if "-->" not in stripped:
                closing = "comment"
            continue
        if current and UNDERLINE.fullmatch(line):
            current.clear()
            continue
        if current and DELIMITER.fullmatch(line):
            current.clear()
            table = True
            continue
        if not stripped or HEADING.match(line) or stripped.startswith("|"):
            close()
            continue
        if set(stripped) <= set("-*_ "):
            close()
            continue
        item = ITEM.match(line)
        if item:
            close()
            stripped = line[item.end() :].strip()
        current.append(stripped)
    close()
    return found


def changes(before: str, after: str) -> Changes:
    """Sort the changes from one version to the next."""
    old, new = paragraphs(before), paragraphs(after)
    sorted_ = Changes()
    gone: list[str] = []
    came: list[str] = []
    matcher = SequenceMatcher(None, old, new, autojunk=False)
    for kind, i1, i2, j1, j2 in matcher.get_opcodes():
        if kind == "replace":
            _pair_up(old[i1:i2], new[j1:j2], sorted_, gone, came)
        elif kind == "delete":
            gone += old[i1:i2]
        elif kind == "insert":
            came += new[j1:j2]
    for paragraph in came:
        if paragraph in gone:
            gone.remove(paragraph)
            sorted_.moved += 1
        else:
            sorted_.added += 1
    sorted_.cut += len(gone)
    return sorted_


def _pair_up(
    old: list[str], new: list[str], sorted_: Changes, gone: list[str], came: list[str]
) -> None:
    """Pair each old paragraph with the new one most like it, then judge each pair."""
    free = list(range(len(new)))
    unmatched: list[str] = []
    for paragraph in old:
        best = max(free, key=lambda index: _similarity(paragraph, new[index]), default=None)
        if best is None or _similarity(paragraph, new[best]) < MIN_SIMILARITY:
            unmatched.append(paragraph)
            continue
        free.remove(best)
        _judge(paragraph, new[best], sorted_)
    left = [new[index] for index in free]
    for paragraph in unmatched:
        if left:
            left.pop(0)
            sorted_.rewritten += 1
        else:
            gone.append(paragraph)
    came += left


def _judge(before: str, after: str, sorted_: Changes) -> None:
    old, new = before.split(), after.split()
    named = _named(old) | _named(new)
    removed = added = 0
    fact = False
    words = SequenceMatcher(None, old, new, autojunk=False)
    for kind, i1, i2, j1, j2 in words.get_opcodes():
        if kind != "equal":
            removed += i2 - i1
            added += j2 - j1
            fact = fact or _fact(old, range(i1, i2), named) or _fact(new, range(j1, j2), named)
            fact = fact or _swapped_names(old[i1:i2], new[j1:j2])
    if fact:
        sorted_.content += 1
    elif added > removed + GROWTH:
        sorted_.grown += 1
    elif removed or added:
        sorted_.kept.append(Change(before, after))


def _fact(words: Sequence[str], changed: range, named: set[str]) -> bool:
    """Whether a changed word holds a fact: a number, code, a link, a task's box, or a name."""
    for index in changed:
        word = words[index]
        if any(character.isdigit() for character in word) or "`" in word:
            return True
        if "://" in word or "](" in word or word.lower() in CHECKBOX:
            return True
        if _name_like(word) and (not _starts(words, index) or _core(word) in named):
            return True
    return False


def _swapped_names(old: Sequence[str], new: Sequence[str]) -> bool:
    """Whether one name-like word was swapped for another."""
    return len(old) == len(new) == 1 and _name_like(old[0]) and _name_like(new[0])


def _named(words: Sequence[str]) -> set[str]:
    """The name-like words the paragraph has in the middle of a sentence."""
    return {
        _core(word)
        for index, word in enumerate(words)
        if _name_like(word) and not _starts(words, index)
    }


def _name_like(word: str) -> bool:
    core = _core(word)
    common = core.lower() in COMMON or core.startswith("I'")
    return core[:1].isupper() and not common


def _core(word: str) -> str:
    return word.strip("\"'([{*_\u201c\u2018)]}.,;:!?\u201d\u2019")


def _starts(words: Sequence[str], index: int) -> bool:
    """Whether the word starts a sentence: first, or after a full stop, a question or a bang."""
    if index == 0:
        return True
    return words[index - 1].rstrip("\"')]*_\u201d\u2019").endswith((".", "!", "?"))


def _closes(closing: str, stripped: str) -> bool:
    if closing == "front matter":
        return stripped in ("---", "...")
    if closing == "comment":
        return "-->" in stripped
    opened = FENCE.match(stripped)
    if opened is None:
        return False
    return opened.group(1)[0] == closing[0] and len(opened.group(1)) >= len(closing)


def _similarity(first: str, second: str) -> float:
    return SequenceMatcher(None, first.split(), second.split(), autojunk=False).ratio()
