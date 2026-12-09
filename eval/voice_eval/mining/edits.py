"""Sorting the changes between two versions of a document: the edits that only swap or cut words.

A writer editing a draft swaps words and cuts them; a model revising its own document adds
paragraphs, grows them by clauses, and rewrites them, and a document kept up to date has its facts
changed. The history mixes all three, and these rules keep the first kind.

Each version is split into prose paragraphs. Headings (ATX and setext), tables, code, comments and
front matter aren't prose; each list item is a paragraph of its own, in a quote or out of one. The
paragraphs are aligned, and a changed paragraph is kept when it's still recognizably the same
paragraph, it grew by no more than `GROWTH` words, and the words changed hold no fact, as the
package's `runs` tells a fact: a number, code, a link, a task's box, or a name. Every other change
is counted once, by why it was dropped: added, cut, moved, rewritten, grown, or a fact.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher

from voice_learner.core.hunks import paragraphs as core_paragraphs
from voice_learner.core.swaps import runs

# How alike a paragraph's words must stay to count as the same paragraph, edited.
MIN_SIMILARITY = 0.5
# How many more words an edit may add than it removes: a swap adds about what it takes away.
GROWTH = 2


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
    """The text's prose paragraphs, as the package splits them, headings left out."""
    return core_paragraphs(text, headings=False)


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
    changed = runs(before, after)
    removed = sum(len(run.before) for run in changed)
    added = sum(len(run.after) for run in changed)
    if any(run.fact for run in changed):
        sorted_.content += 1
    elif added > removed + GROWTH:
        sorted_.grown += 1
    elif removed or added:
        sorted_.kept.append(Change(before, after))


def _similarity(first: str, second: str) -> float:
    return SequenceMatcher(None, first.split(), second.split(), autojunk=False).ratio()
