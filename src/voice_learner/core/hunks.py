"""Splitting the change from one text to the next into hunks: the paragraphs that changed.

A text is split into paragraphs first, each on one line. Headings are paragraphs of their own, and
so is each list item, in a quote or out of one. Code (fenced, or indented outside a list), tables,
comments and front matter aren't prose, and aren't paragraphs. A comment's line keeps the prose
after it. In a list, any bullet or number starts an item. Outside one, only a bullet or a `1.`
starts a list item in the middle of a paragraph; another number there is a line of the paragraph
wrapped, as Markdown has it. An item with no words, a marker alone or one holding only markup, is
no paragraph.

The paragraphs that stayed in place are left aside. Of the rest, a paragraph found again word for
word only moved, one for one, and is no hunk. What's left is paired by how alike the words are, in
any case, the best fits first, among paragraphs no more than `WINDOW` places apart: a paragraph
moved and edited is an edit, unless it moved further than that. Each pair is a hunk of the paragraph
before and after; a paragraph left unpaired was cut, with nothing after, or added, with nothing
before.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

# How alike two paragraphs' words must be, in any case, to count as one paragraph, edited.
MIN_SIMILARITY = 0.5
# How far apart, in the paragraphs left over, two may be and still be compared for a pair.
WINDOW = 100

FENCE = re.compile(r"\s*(`{3,}|~{3,})")
QUOTE = re.compile(r"\s*(?:>\s?)+")
ITEM = re.compile(r"\s*(?:([-*+])|(\d+)[.)])(?:\s+|$)")
HEADING = re.compile(r" {0,3}(#{1,6})(?:\s+|$)")
CLOSING_HASHES = re.compile(r"\s+#+\s*$")
UNDERLINE = re.compile(r"\s*(?:=+|-+)\s*")
DELIMITER = re.compile(r"\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)+\|?\s*")
COMMENT = re.compile(r"<!--.*?-->")
YAML = re.compile(r"\s*$|\s*#|\s*[\w.-]+\s*:|\s*-\s|\s+\S")
WORD = re.compile(r"\w+")


@dataclass(frozen=True, slots=True)
class Hunk:
    """A paragraph before and after a change: nothing before one added, nothing after one cut."""

    before: str
    after: str


def hunks(before: str, after: str) -> list[Hunk]:
    """The paragraphs changed from one text to the next, in the order of the text before."""
    old, new = paragraphs(before), paragraphs(after)
    gone: list[int] = []
    came: list[int] = []
    for kind, i1, i2, j1, j2 in SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if kind != "equal":
            gone += range(i1, i2)
            came += range(j1, j2)
    gone, came = _without_moves(gone, came, old, new)
    pairs = _best_pairs([old[index] for index in gone], [new[index] for index in came])
    paired_old = {gone[first] for first, _ in pairs}
    paired_new = {came[second] for _, second in pairs}
    found = [(gone[first], Hunk(old[gone[first]], new[came[second]])) for first, second in pairs]
    found += [(index, Hunk(old[index], "")) for index in gone if index not in paired_old]
    found += [(len(old) + index, Hunk("", new[index])) for index in came if index not in paired_new]
    return [hunk for _, hunk in sorted(found, key=lambda item: item[0])]


def paragraphs(text: str, *, headings: bool = True, quotes: bool = True) -> list[str]:
    """The text's paragraphs, each on one line, in order; headings and quotes unless left out."""
    found: list[str] = []
    current: list[str] = []
    closing: str | None = None  # what ends the block being skipped: a fence, a comment
    table = False
    in_list = False

    def close() -> None:
        if current:
            found.append(" ".join(current))
            current.clear()

    lines = text.splitlines()
    for raw in lines[_front_matter_end(lines) + 1 :]:
        quoted = QUOTE.match(raw) is not None
        line = QUOTE.sub("", raw, count=1) if quoted else raw
        stripped = line.strip()
        if closing is not None:
            if _closes(closing, stripped):
                closing = None
            continue
        if table:
            table = bool(stripped)
            continue
        if quoted and not quotes:
            close()
            continue
        if stripped.startswith("<!--"):
            close()
            if "-->" not in stripped:
                closing = "comment"
                continue
            line = COMMENT.sub("", line)
            stripped = line.strip()
            if not stripped:
                continue
        opened = FENCE.match(line)
        if opened:
            close()
            closing = opened.group(1)
            continue
        expanded = line.expandtabs(4)
        indent = len(expanded) - len(expanded.lstrip())
        if stripped and indent >= 4 and not current and not in_list:
            continue
        if current and UNDERLINE.fullmatch(line):
            if headings:
                close()
            current.clear()
            continue
        if current and DELIMITER.fullmatch(line):
            current.clear()
            table = True
            continue
        heading = HEADING.match(line)
        if heading:
            close()
            title = CLOSING_HASHES.sub("", line[heading.end() :]).strip()
            if headings and title:
                found.append(title)
            continue
        if not stripped or stripped.startswith("|") or _thematic_break(stripped):
            close()
            continue
        item = ITEM.match(line)
        # An item with no words: a marker alone, or one holding only another marker or markup.
        empty = item is not None and not paragraphs(line[item.end() :])
        if empty and (in_list or not current):
            close()
            in_list = True
            continue
        if item and not empty and (in_list or not current or item.group(1) or item.group(2) == "1"):
            close()
            in_list = True
            stripped = line[item.end() :].strip()
        elif not current and indent == 0:
            in_list = False
        current.append(stripped)
    close()
    return found


def _without_moves(
    gone: list[int], came: list[int], old: list[str], new: list[str]
) -> tuple[list[int], list[int]]:
    """The paragraphs left once each found again word for word is matched with its twin."""
    twins: dict[str, list[int]] = {}
    for index in came:
        twins.setdefault(new[index], []).append(index)
    moved_new: set[int] = set()
    left: list[int] = []
    for index in gone:
        found = twins.get(old[index])
        if found:
            moved_new.add(found.pop(0))
        else:
            left.append(index)
    return left, [index for index in came if index not in moved_new]


def _best_pairs(old: list[str], new: list[str]) -> list[tuple[int, int]]:
    """Pairs of an old and a new paragraph alike enough, the best fits first, each used once.

    Paragraphs with the very same words, changed only in case or punctuation, pair first, in order:
    nothing fits better. The rest are compared within `WINDOW` places of where each would sit, the
    quick upper bounds `difflib` offers ruling most combinations out before the full comparison.
    """
    old_words, new_words = [_words(text) for text in old], [_words(text) for text in new]
    pairs: list[tuple[int, int]] = []
    same: dict[tuple[str, ...], list[int]] = {}
    for second, words in enumerate(new_words):
        same.setdefault(tuple(words), []).append(second)
    used_old: set[int] = set()
    used_new: set[int] = set()
    for first, words in enumerate(old_words):
        found = same.get(tuple(words))
        if words and found:
            second = found.pop(0)
            pairs.append((first, second))
            used_old.add(first)
            used_new.add(second)
    scored: list[tuple[float, int, int]] = []
    scale = len(new) / len(old) if old else 0.0
    for first, words in enumerate(old_words):
        if first in used_old:
            continue
        matcher = SequenceMatcher(None, autojunk=False)
        matcher.set_seq2(words)
        centre = round(first * scale)
        for second in range(max(0, centre - WINDOW), min(len(new), centre + WINDOW + 1)):
            if second in used_new:
                continue
            matcher.set_seq1(new_words[second])
            if min(matcher.real_quick_ratio(), matcher.quick_ratio()) < MIN_SIMILARITY:
                continue
            score = matcher.ratio()
            if score >= MIN_SIMILARITY:
                scored.append((score, first, second))
    for _, first, second in sorted(scored, key=lambda item: (-item[0], item[1], item[2])):
        if first not in used_old and second not in used_new:
            used_old.add(first)
            used_new.add(second)
            pairs.append((first, second))
    return pairs


def _words(text: str) -> list[str]:
    """A paragraph's words, in any case, without their punctuation."""
    return WORD.findall(text.lower())


def _thematic_break(stripped: str) -> bool:
    """Whether a line is a thematic break: three or more of `-`, `*` or `_`, spaces between."""
    return set(stripped) <= set("-*_ ") and len(stripped.replace(" ", "")) >= 3


def _front_matter_end(lines: list[str]) -> int:
    """The index of the line closing the front matter, or -1 when the text has none."""
    if not lines or lines[0].strip() != "---":
        return -1
    for index, line in enumerate(lines[1:], start=1):
        if line.strip() in ("---", "..."):
            return index
        if not YAML.match(line):
            return -1
    return -1


def _closes(closing: str, stripped: str) -> bool:
    if closing == "comment":
        return "-->" in stripped
    opened = FENCE.match(stripped)
    if opened is None:
        return False
    return opened.group(1)[0] == closing[0] and len(opened.group(1)) >= len(closing)
