"""`check`: a voice's banned words, phrases and patterns, found in a text by plain code.

A rule's `voice` block can ban words and phrases, patterns, and loose patterns (its `[[banned]]`
entries). Code finds the first two; a loose pattern, described and shown by example, is the model's
to find in the cut pass. Words are found whole and in any case: "genuinely" catches "Genuinely" and
not "genuineness"; a hyphen counts as part of a word, and "load-bearing" is one. A word's edges are
held to that only where they're letters or digits: "e.g." is found in "e.g.this", and "--" in
"x--y". The spaces in a phrase match any run of spaces or a line break. A word's forms are found
together, the longest first, and a place is found once. Patterns are regular expressions, matched as
written. A finding says what the voice says instead, when the entry does.

Only prose is checked. Code blocks fenced with backticks or tildes, in a list or a quote too, and
code spans, a line break inside one included, are skipped: a code sample isn't prose. So are link
targets, URLs and HTML tags. A code block marked only by its indent, with no fence, is checked as
prose; telling one from an indented paragraph takes a full Markdown parser.

The model judges what code can't: loose patterns, and the rules that ban nothing. This module needs
no model.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from voice_learner.core.documents import LINE
from voice_learner.core.voice import Voice

FENCE = re.compile(r"[ \t>]*(`{3,}|~{3,})(.*)")

# What isn't prose inside a run of prose lines. Each alternative is one kind, in this order: a code
# span, a link's target, an autolink, an email autolink, a bare URL, an HTML comment, an HTML tag,
# a link reference definition.
NOT_PROSE = re.compile(
    r"(?<!`)(`+)(?!`).+?(?<!`)\1(?!`)"
    r"|\]\((?:[^()\s]|\([^()\s]*\))*(?:\s+(?:\"[^\"]*\"|'[^']*'|\([^()]*\)))?\s*\)"
    r"|<[A-Za-z][A-Za-z0-9+.-]{1,31}:[^\s<>]*>"
    r"|<[^\s@<>]+@[^\s@<>]+>"
    r"|\bhttps?://[^\s<>]*[^\s<>.,;:!?'\")\]]"
    r"|<!--.*?-->"
    r"|</?[A-Za-z][A-Za-z0-9-]*(?:\s[^<>]*)?/?>"
    r"|^[ \t>]*\[[^\]\n]+\]:[ \t]*\S+",
    re.DOTALL | re.MULTILINE,
)


@dataclass(frozen=True, slots=True)
class Finding:
    """One place a text breaks a rule's declared check."""

    rule: str
    line: int
    found: str
    reason: str
    alternatives: tuple[str, ...] = ()
    # Which of the rule's banned entries found it, by its place among them.
    entry: int = 0


def check(voice: Voice, text: str) -> list[Finding]:
    """Every place the text uses a banned word, phrase or pattern, in the order they appear."""
    skipped = bytearray(len(text))
    for start, end in _not_prose(text):
        skipped[start:end] = b"\x01" * (end - start)
    found: list[tuple[int, Finding]] = []
    for section in voice.rules.sections:
        for index, entry in enumerate(section.data.banned):
            if entry.words:
                search, describe = _words(entry.words)
            elif entry.pattern is not None:
                search = re.compile(entry.pattern)
                describe = _always(entry.description or f"matches '{entry.pattern}'")
            else:
                continue
            position = 0
            while (match := search.search(text, position)) is not None:
                start, end = match.span()
                if start == end or 1 in skipped[start:end]:
                    position = start + 1
                    continue
                line = text.count("\n", 0, start) + 1
                finding = Finding(
                    section.title, line, match.group(0), describe(match), entry.alternatives, index
                )
                found.append((start, finding))
                position = end
    return [finding for _, finding in sorted(found, key=lambda item: item[0])]


def _always(reason: str) -> Callable[[re.Match[str]], str]:
    """The same reason for every match."""

    def describe(_match: re.Match[str]) -> str:
        return reason

    return describe


def _words(forms: tuple[str, ...]) -> tuple[re.Pattern[str], Callable[[re.Match[str]], str]]:
    """One search for every form of a word, longest first, and the reason for a match."""
    ordered = sorted(forms, key=lambda form: len(form.strip()), reverse=True)
    search = re.compile(
        "|".join(f"(?P<f{index}>{_word(form).pattern})" for index, form in enumerate(ordered)),
        re.IGNORECASE,
    )

    def describe(match: re.Match[str]) -> str:
        index = int((match.lastgroup or "f0")[1:])
        return f"uses '{ordered[index].strip()}'"

    return search, describe


def _word(word: str) -> re.Pattern[str]:
    """A word or phrase, found whole, in any case, across any spacing."""
    core = word.strip()
    body = r"\s+".join(re.escape(part) for part in core.split())
    before = r"(?<![\w-])" if re.match(r"\w", core) else ""
    after = r"(?![\w-])" if re.search(r"\w\Z", core) else ""
    return re.compile(before + body + after, re.IGNORECASE)


def _not_prose(text: str) -> list[tuple[int, int]]:
    """Where the text isn't prose, as offsets: code blocks, then what each run of prose holds."""
    ranges: list[tuple[int, int]] = []
    fence: tuple[str, int] | None = None
    prose = 0  # where the run of prose lines being gathered starts
    offset = 0
    for line in LINE.findall(text):
        content = line.rstrip("\r\n")
        if offset == 0:
            content = content.removeprefix("﻿")
        end = offset + len(line)
        if fence is not None:
            char, length = fence
            if re.fullmatch(rf"[ \t>]*{re.escape(char)}{{{length},}}[ \t]*", content):
                fence = None
            ranges.append((offset, end))
            prose = end
        elif (opened := FENCE.fullmatch(content)) and not (
            opened.group(1)[0] == "`" and "`" in opened.group(2)
        ):
            ranges += _inline(text, prose, offset)
            fence = (opened.group(1)[0], len(opened.group(1)))
            ranges.append((offset, end))
            prose = end
        elif not content.strip(" \t>"):
            ranges += _inline(text, prose, offset)
            prose = end
        offset = end
    return ranges + _inline(text, prose, len(text))


def _inline(text: str, start: int, end: int) -> list[tuple[int, int]]:
    return [match.span() for match in NOT_PROSE.finditer(text, start, end)]
