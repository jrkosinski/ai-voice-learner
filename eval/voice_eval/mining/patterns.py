"""Reading the curated pairs out of an edit patterns file, as the `learn-tone` skill writes them.

Each pair is two paragraphs under a `## ` section: `**Mine:**` with the model's line in quotes,
then `**<Name>'s:**` with the person's. The closing quote is the first that ends the paragraph or
comes before commentary, which starts with a capital, a digit or a bracket; quotes inside the line
are part of it. Anything after the closing quote is commentary, and so is every other paragraph. A
line that can't be read that way, or is empty, makes no pair, and so does a model's line with no
answer after it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MINE = re.compile(r"\*\*Mine:\*\*\s*")
THEIRS = re.compile(r"\*\*[^*]+['\u2019]s:\*\*\s*")
QUOTED = re.compile(r"[\"\u201c](.*?\S)[\"\u201d](?=\s*$|\s+[A-Z(\d])")


@dataclass(frozen=True, slots=True)
class Curated:
    """One curated pair: its section, the model's line and the person's."""

    section: str
    before: str
    after: str


def curated(text: str) -> list[Curated]:
    """Every curated pair in the file, in order."""
    found: list[Curated] = []
    section = ""
    mine: str | None = None
    for block in re.split(r"\n\s*\n", text):
        paragraph = " ".join(line.strip() for line in block.splitlines() if line.strip())
        if paragraph.startswith("## "):
            section, mine = paragraph[3:].strip(), None
        elif (start := MINE.match(paragraph)) is not None:
            mine = _quoted(paragraph[start.end() :])
        elif (start := THEIRS.match(paragraph)) is not None and mine is not None:
            theirs = _quoted(paragraph[start.end() :])
            if theirs is not None:
                found.append(Curated(section, mine, theirs))
            mine = None
    return found


def _quoted(text: str) -> str | None:
    match = QUOTED.match(text)
    return match.group(1).strip() if match else None
