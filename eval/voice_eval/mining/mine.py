"""Mining a repo into two sets of pairs: edits from its history to learn from, curated ones to test.

The history gives a pair for each paragraph a writer edited between one commit of a document and the
next on the repo's first-parent line, sorted by `edits`' rules. A step to a commit with a Claude
co-author line is Claude's own revision and is skipped, and so is a merge, which says nothing about
who made what it brings. The curated pairs come from every version of an edit patterns file, held
out as the test set. A mined pair that makes one of their edits (the curated line before in its
before, the line after in its after, and the line before gone from it) is left out of training: the
test never scores what was learned from. The same edit found twice, in two documents or two steps,
is one pair. Every pair is sanitized against the kept-out terms.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from voice_eval.mining.edits import changes
from voice_eval.mining.git import markdown_files, toplevel, tracked, versions
from voice_eval.mining.patterns import curated
from voice_eval.mining.sanitize import sanitize, scrub
from voice_learner.core.pairs import Channel, Context, Pair


@dataclass(slots=True)
class Report:
    """What the mining read, kept and dropped."""

    files: int = 0
    steps: int = 0
    by_claude: int = 0
    merges: int = 0
    kept: int = 0
    added: int = 0
    cut: int = 0
    moved: int = 0
    rewritten: int = 0
    grown: int = 0
    content: int = 0
    dropped_for_mentions: int = 0
    overlapping_test: int = 0
    curated: int = 0


@dataclass(slots=True)
class Mined:
    """The training pairs, the test pairs, and the report."""

    train: list[Pair] = field(default_factory=list)
    test: list[Pair] = field(default_factory=list)
    report: Report = field(default_factory=Report)


def mine(
    repo: Path, *, patterns: str | None, exclude: Sequence[str], terms: Sequence[str]
) -> Mined:
    """Mine the history of the repo holding `repo`, and its patterns file.

    The patterns file is named from the repo's top, or by an absolute path; one the repo doesn't
    track is refused with `ValueError`.
    """
    top = toplevel(repo)
    mined = Mined()
    skip = list(exclude)
    if patterns is not None:
        name = tracked(top, patterns)
        mined.test = _curated(top, name, terms, mined.report)
        skip.append(name)
    held_out = [(_bounded(pair.before), _bounded(pair.after)) for pair in mined.test]
    seen: set[tuple[str, str]] = set()
    for path in markdown_files(top, exclude=skip):
        mined.report.files += 1
        found = versions(top, path)
        for earlier, later in itertools.pairwise(found):
            mined.report.steps += 1
            if later.by_claude:
                mined.report.by_claude += 1
                continue
            if later.merge:
                mined.report.merges += 1
                continue
            sorted_ = changes(earlier.text, later.text)
            for count in ("added", "cut", "moved", "rewritten", "grown", "content"):
                setattr(mined.report, count, getattr(mined.report, count) + getattr(sorted_, count))
            for change in sorted_.kept:
                mined.report.kept += 1
                clean = sanitize(change.before, change.after, terms)
                if clean is None:
                    mined.report.dropped_for_mentions += 1
                    continue
                before, after = _normal(clean[0]), _normal(clean[1])
                if any(
                    b.search(before) and a.search(after) and not b.search(after)
                    for b, a in held_out
                ):
                    mined.report.overlapping_test += 1
                    continue
                if clean in seen:
                    continue
                seen.add(clean)
                context = {
                    "source": "history",
                    "path": scrub(path, terms),
                    "commit": later.commit[:12],
                }
                mined.train.append(
                    Pair(clean[0], clean[1], Channel.FILE_EDIT, later.time, Context(context))
                )
    return mined


def _curated(repo: Path, patterns: str, terms: Sequence[str], report: Report) -> list[Pair]:
    pairs: list[Pair] = []
    seen: set[tuple[str, str]] = set()
    for version in versions(repo, patterns):
        for found in curated(version.text):
            if (found.before, found.after) in seen:
                continue
            seen.add((found.before, found.after))
            report.curated += 1
            clean = sanitize(found.before, found.after, terms)
            if clean is None:
                report.dropped_for_mentions += 1
                continue
            context = Context({"source": "patterns", "section": scrub(found.section, terms)})
            pairs.append(Pair(clean[0], clean[1], Channel.BEFORE_AFTER, version.time, context))
    return pairs


def _normal(text: str) -> str:
    return " ".join(text.lower().split())


def _bounded(text: str) -> re.Pattern[str]:
    """A test pair's side, found whole in a mined pair's: at word edges, spacing aside."""
    return re.compile(rf"(?<![^\W_]){re.escape(_normal(text))}(?![^\W_])")
