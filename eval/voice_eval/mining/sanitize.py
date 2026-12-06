"""Keeping named terms out of mined pairs.

A term is found in any case, at the edges of words: "Sam" isn't in "same", and "Acme" is in
"Acme-core" and in "AcmeCorp". A term of several words is found whatever lies between them: spaces,
markup, a hyphen, an underscore. Where the edit leaves every mention alone, each is swapped for
`PLACEHOLDER` on both sides, in one pass, and the edit reads the same. Where the edit touches one
(adds it, removes it, or swaps it for another), the pair is about the name, and it's dropped.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence

PLACEHOLDER = "[name]"


def terms(text: str) -> list[str]:
    """A terms file's terms: one a line, blank lines and `#` comments skipped."""
    lines = (line.strip() for line in text.splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def scrub(text: str, kept_out: Sequence[str]) -> str:
    """The text with every mention of a term swapped for the placeholder."""
    found = _pattern(kept_out)
    return found.sub(PLACEHOLDER, text) if found else text


def sanitize(before: str, after: str, kept_out: Sequence[str]) -> tuple[str, str] | None:
    """The pair with its mentions swapped out, or None if the edit touches one."""
    if _mentions(before, kept_out) != _mentions(after, kept_out):
        return None
    clean = scrub(before, kept_out), scrub(after, kept_out)
    return None if clean[0] == clean[1] else clean


def _body(term: str) -> str | None:
    words = re.findall(r"[^\W_]+", term)
    return r"[\W_]+".join(re.escape(word) for word in words) if words else None


def _pattern(kept_out: Sequence[str]) -> re.Pattern[str] | None:
    bodies = [body for term in sorted(kept_out, key=len, reverse=True) if (body := _body(term))]
    if not bodies:
        return None
    alternatives = "|".join(f"(?i:{body})" for body in bodies)
    return re.compile(rf"(?<![^\W_])(?:{alternatives})(?![^\W_A-Z])")


def _mentions(text: str, kept_out: Sequence[str]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for term in kept_out:
        found = _pattern([term])
        if found:
            counts[term.lower()] += len(found.findall(text))
    return counts
