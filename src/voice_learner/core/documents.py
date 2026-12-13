"""A voice's documents: its rules (layer 2) and its essence (layer 3), as Markdown a person edits.

Each `## ` heading starts a section: a rule in `WritingStyle.md`, a claim in `Essence.md`. What
comes before the first one is the preamble. A section may hold one fenced code block whose info
string is `voice`: TOML with the system's data about it. Everything else is the person's.

The text is the source of truth. A document keeps each section's text exactly as read, and writes
back byte for byte. New data rewrites only its section's `voice` block, adding one at the end of
the section if there was none and removing it when the data goes back to the default.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, Literal

HEADING = re.compile(r"##(?:[ \t](.*))?")
FENCE_OPEN = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")
NUMBERED = re.compile(r"(\d+)\.(?:[ \t]+(.*))?", re.DOTALL)
CLOSING_HASHES = re.compile(r"(?:^|[ \t]+)#+[ \t]*$")
LINE = re.compile(r"[^\n]*\n|[^\n]+\Z")


class VoiceFormatError(ValueError):
    """A voice file that can't be read, and why."""


class ReadOnlyError(VoiceFormatError):
    """A voice document the person keeps read-only: the system leaves it as it is."""


def _check_text(value: str, what: str) -> None:
    if not value:
        raise ValueError(f"{what} must be text with a character in it")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ValueError(f"{what} isn't valid Unicode text: {error.reason}") from error


@dataclass(frozen=True, slots=True)
class Banned:
    """One thing the voice doesn't say, and what it says instead.

    It's one of three kinds. A word or phrase (`words`, with any other forms of it) and a pattern
    (`pattern`, a regular expression) are things plain code finds. A loose pattern, too loose for
    a regular expression, has neither: its `description` says what it is and its `examples` show
    it, at least one, and the model looks for it. A description may also say what a pattern
    matches; a word takes none, and only a loose pattern takes examples. `alternatives` are what
    the voice says instead, any number of them or none.
    """

    words: tuple[str, ...] = ()
    pattern: str | None = None
    description: str | None = None
    examples: tuple[str, ...] = ()
    alternatives: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Refuse an entry that isn't one thing clearly, or text that can't be found."""
        for name in ("words", "examples", "alternatives"):
            value = getattr(self, name)
            if not isinstance(value, tuple) or not all(isinstance(item, str) for item in value):
                raise ValueError(f"{name} must be a tuple of text")
        for name in ("pattern", "description"):
            if getattr(self, name) is not None and not isinstance(getattr(self, name), str):
                raise ValueError(f"{name} must be text")
        if self.words and self.pattern is not None:
            raise ValueError("a banned entry is a word or a pattern, not both")
        if self.words and (self.description is not None or self.examples):
            raise ValueError("a banned word takes no description or examples; a loose pattern does")
        if self.pattern is not None and self.examples:
            raise ValueError("a banned pattern takes no examples; a loose pattern does")
        if not self.words and self.pattern is None and not (self.description and self.examples):
            raise ValueError(
                "a banned entry needs a word, a pattern, or a description with an example"
            )
        for word in self.words:
            _check_text(word, "words")
            if not word.strip():
                raise ValueError("a word needs a character other than a space in it")
        if self.pattern is not None:
            _check_pattern(self.pattern)
        if self.description is not None:
            _check_text(self.description.strip(), "description")
        for value in (*self.examples, *self.alternatives):
            _check_text(value.strip(), "examples and alternatives")

    @property
    def kind(self) -> Literal["word", "pattern", "loose"]:
        """Which of the three kinds the entry is."""
        if self.words:
            return "word"
        return "pattern" if self.pattern is not None else "loose"


def _check_pattern(pattern: str) -> None:
    _check_text(pattern, "pattern")
    try:
        compiled = re.compile(pattern)
    except re.error as error:
        raise ValueError(f"pattern {pattern!r} doesn't compile: {error}") from error
    if any(
        match.start() == match.end()
        for probe in ("", " ", "a", "a b.\n")
        for match in compiled.finditer(probe)
    ):
        raise ValueError(f"pattern {pattern!r} can match empty text, and would be found everywhere")


@dataclass(frozen=True, slots=True)
class Evidence:
    """How many pairs bore a rule out, how many went against it, and how often own writing broke it.

    `own` counts the paragraphs of the person's own writing that break the rule: what they added to
    drafts, and their samples.
    """

    supporting: int = 0
    against: int = 0
    own: int = 0

    def __post_init__(self) -> None:
        """Refuse a count that isn't a whole number, zero or more."""
        for count in (self.supporting, self.against, self.own):
            if type(count) is not int or count < 0:
                raise ValueError("evidence counts must be whole numbers, zero or more")


@dataclass(frozen=True, slots=True)
class RuleData:
    """The system's data about a rule: pinned by the person, what it bans, the evidence so far.

    `pinned` is True for a rule that's the person's, False for one they handed back to the system,
    and None for one that's neither yet (`voice_learner.core.layers`).
    """

    pinned: bool | None = None
    banned: tuple[Banned, ...] = ()
    evidence: Evidence = Evidence()

    def __post_init__(self) -> None:
        """Refuse values that couldn't be written and read back."""
        if self.pinned is not None and type(self.pinned) is not bool:
            raise ValueError("pinned must be true or false")
        if not isinstance(self.banned, tuple) or not all(
            isinstance(entry, Banned) for entry in self.banned
        ):
            raise ValueError("banned must be a tuple of banned entries")
        if not isinstance(self.evidence, Evidence):
            raise ValueError("evidence must be an Evidence")


@dataclass(frozen=True, slots=True)
class ClaimData:
    """The system's data about a claim in the essence: pinned, and the rules it unifies.

    `pinned` is as a rule's is.
    """

    pinned: bool | None = None
    unifies: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Refuse values that couldn't be written and read back."""
        if self.pinned is not None and type(self.pinned) is not bool:
            raise ValueError("pinned must be true or false")
        for rule in self.unifies:
            if not isinstance(rule, str):
                raise ValueError("unifies must name rules")
            _check_text(rule, "unifies")


@dataclass(frozen=True)
class Format[D]:
    """How a document's sections read their data from a `voice` block, and write it back."""

    read: Callable[[dict[str, Any], str], D]
    write: Callable[[D, str], str]
    default: D


@dataclass(frozen=True)
class Section[D]:
    """One `## ` section: its text exactly as written, and what was read from it.

    `block` is where the `voice` block sits in `text`, as character offsets from the start of its
    opening fence line to the end of its closing one.
    """

    text: str
    title: str
    number: int | None
    data: D
    block: tuple[int, int] | None = None

    def without_block(self) -> str:
        """The section as the person wrote it, heading included, the `voice` block taken out."""
        if self.block is None:
            return self.text
        start, end = self.block
        removed = _without_block(self.text, start, end)
        after = self.text[end:]
        before = removed[: len(removed) - len(after)]
        # Text right after the block would run into the paragraph before it; keep them apart.
        if after[:1] not in ("", "\n", "\r") and not before.endswith(("\n\n", "\n\r\n")):
            return before + _line_end(before, "\n") + after
        return removed


@dataclass(frozen=True)
class Document[D]:
    """A voice document: the preamble and the sections, and the text it was read from."""

    preamble: str
    sections: tuple[Section[D], ...]
    source: str
    format: Format[D] = field(repr=False, compare=False)

    def render(self) -> str:
        """Write the document out: the text it was read from, with any new data in place."""
        return self.preamble + "".join(section.text for section in self.sections)

    def without_blocks(self) -> str:
        """The document as the person wrote it, with the system's `voice` blocks taken out."""
        return self.preamble + "".join(section.without_block() for section in self.sections)

    def section(self, title: str) -> Section[D]:
        """Return the section with this title."""
        for section in self.sections:
            if section.title == title:
                return section
        raise KeyError(title)

    def with_data(self, title: str, data: D) -> Document[D]:
        """Return the document with new data for one section, and every other byte unchanged."""
        old = self.section(title)
        if data == old.data:
            return self
        text = _with_block(old, data, self.format)
        updated = replace(old, text=text, data=data, block=_find_block(text))
        sections = tuple(updated if section is old else section for section in self.sections)
        return replace(self, sections=sections)

    def takes_sections(self) -> bool:
        """Whether a section can be added at the end: the text doesn't end in an open code block."""
        return not _scan(self.render()).unclosed

    def with_section(self, title: str, body: str, data: D) -> Document[D]:
        """Return the document with a section added at the end, after a blank line.

        Every byte before it is kept. The section is numbered after the highest number the others
        have, if any has one. Its heading and body are written in the document's own line endings,
        then read back: a section that wouldn't come back as itself, one section with this title,
        is refused, and so is one that would leave a code block open for the next to fall into.
        """
        if any(section.title == title for section in self.sections):
            raise ValueError(f"a section is titled {title!r} already")
        text = self.render()
        nl = "\r\n" if "\r\n" in text else "\n"
        numbers = [section.number for section in self.sections if section.number is not None]
        heading = f"## {max(numbers) + 1}. {title}" if numbers else f"## {title}"
        lines = [heading, "", *body.strip().replace("\r\n", "\n").split("\n")]
        if text and not text.endswith("\n"):
            text += nl
        if text and not text.endswith(("\n\n", "\n\r\n")):
            text += nl
        try:
            read = parse_document(text + "".join(line + nl for line in lines), self.format)
        except VoiceFormatError as error:
            raise ValueError(f"the section can't be added: {error}") from error
        if len(read.sections) != len(self.sections) + 1 or read.sections[-1].title != title:
            raise ValueError(f"{title!r} wouldn't read back as one section with that title")
        if _scan(read.sections[-1].text).unclosed:
            raise ValueError(f"the section {title!r} would end inside a code block left open")
        return replace(read.with_data(title, data), source=self.source)


def _line_end(line: str, fallback: str) -> str:
    """The line's own ending, or `fallback` for a last line that has none."""
    if line.endswith("\r\n"):
        return "\r\n"
    return "\n" if line.endswith("\n") else fallback


def _with_block[D](section: Section[D], data: D, fmt: Format[D]) -> str:
    text = section.text
    if section.block is not None:
        start, end = section.block
        if data == fmt.default:
            return _without_block(text, start, end)
        lines: list[str] = LINE.findall(text[start:end])
        opening, closing = lines[0], lines[-1]
        written = fmt.write(data, _line_end(opening, "\n"))
        return text[:start] + opening + written + closing + text[end:]
    if _scan(text).unclosed:
        raise VoiceFormatError(
            f"{section.title!r} ends inside an unclosed code block; "
            "close it before data can be added"
        )
    lines = LINE.findall(text)
    last = max((i for i, line in enumerate(lines) if line.strip()), default=0)
    content, trailing = "".join(lines[: last + 1]), "".join(lines[last + 1 :])
    nl = _line_end(content, "\r\n" if "\r\n" in text else "\n")
    block = f"```voice{nl}{fmt.write(data, nl)}```"
    if content.endswith("\n"):
        return f"{content}{nl}{block}{nl}{trailing}"
    return f"{content}{nl}{nl}{block}"


def _without_block(text: str, start: int, end: int) -> str:
    # The inverse of adding a block: take the blank line before it too, and for a block that ended
    # the file with no final newline, the line ending before that.
    before, after = text[:start], text[end:]
    blank = re.search(r"\r?\n(\r?\n)\Z", before)
    if blank:
        before = before[: blank.start(1)]
        if not after and not text[start:end].endswith("\n"):
            before = before[: blank.start()]
    return before + after


def _find_block(text: str) -> tuple[int, int] | None:
    # Only called on a section `with_data` just wrote, which holds one block at most.
    blocks = _scan(text).blocks
    return (blocks[0][0], blocks[0][1]) if blocks else None


@dataclass(frozen=True, slots=True)
class _Scan:
    headings: list[tuple[int, str]]  # offset, raw title
    blocks: list[tuple[int, int, str]]  # start, end, body
    unclosed: bool  # an ordinary code block runs to the end of the text


def _scan(text: str) -> _Scan:
    """Find the top-level `## ` headings and `voice` blocks: offsets, titles, and block bodies.

    A `voice` block's opening fence starts the line; an indented one, in a list or a quote, is
    ordinary code. A byte order mark at the very start belongs to the preamble.
    """
    headings: list[tuple[int, str]] = []
    blocks: list[tuple[int, int, str]] = []
    fence: tuple[str, int, bool, int, int] | None = None  # char, length, is voice, start, body
    offset = 0
    for line in LINE.findall(text):
        content = line.rstrip("\r\n")
        mark = 1 if offset == 0 and content.startswith("\ufeff") else 0
        content = content[mark:]
        if fence is None:
            opened = FENCE_OPEN.fullmatch(content)
            heading = HEADING.fullmatch(content)
            if opened and not (opened.group(1)[0] == "`" and "`" in opened.group(2)):
                run = opened.group(1)
                is_voice = opened.group(2).strip() == "voice" and content.startswith(run)
                fence = (run[0], len(run), is_voice, offset + mark, offset + len(line))
            elif heading:
                headings.append((offset + mark, heading.group(1) or ""))
        else:
            char, length, is_voice, start, body = fence
            if re.fullmatch(rf" {{0,3}}{re.escape(char)}{{{length},}}[ \t]*", content):
                if is_voice:
                    blocks.append((start, offset + len(line), text[body:offset]))
                fence = None
        offset += len(line)
    if fence is not None and fence[2]:
        raise VoiceFormatError("a voice block is never closed")
    return _Scan(headings, blocks, unclosed=fence is not None)


def _title(raw: str) -> tuple[int | None, str]:
    text = CLOSING_HASHES.sub("", raw.strip()).strip()
    numbered = NUMBERED.fullmatch(text)
    number, title = (
        (int(numbered.group(1)), (numbered.group(2) or "").strip()) if numbered else (None, text)
    )
    if not title:
        raise VoiceFormatError("a section heading needs a title")
    return number, title


def parse_document[D](text: str, fmt: Format[D]) -> Document[D]:
    """Read a voice document, refusing headings, blocks and data it can't make sense of."""
    scan = _scan(text)
    headings, blocks = scan.headings, scan.blocks
    starts = [offset for offset, _ in headings]
    preamble_end = starts[0] if starts else len(text)
    if any(start < preamble_end for start, _, _ in blocks):
        raise VoiceFormatError("a voice block belongs under a section, not in the preamble")
    sections: list[Section[D]] = []
    seen: set[str] = set()
    for index, (start, raw) in enumerate(headings):
        end = starts[index + 1] if index + 1 < len(starts) else len(text)
        number, title = _title(raw)
        if title in seen:
            raise VoiceFormatError(f"two sections are titled {title!r}; titles have to differ")
        seen.add(title)
        mine = [block for block in blocks if start <= block[0] < end]
        if len(mine) > 1:
            raise VoiceFormatError(f"{title!r} has two voice blocks; a section holds one")
        data, span = fmt.default, None
        if mine:
            block_start, block_end, body = mine[0]
            try:
                table = tomllib.loads(body)
            except tomllib.TOMLDecodeError as error:
                raise VoiceFormatError(
                    f"{title!r}: the voice block isn't valid TOML: {error}"
                ) from error
            data, span = fmt.read(table, title), (block_start - start, block_end - start)
        sections.append(Section(text[start:end], title, number, data, span))
    return Document(text[:preamble_end], tuple(sections), text, fmt)


# The data's TOML: read strictly, written in one fixed form.


def _only(table: dict[str, Any], allowed: set[str], title: str, where: str = "") -> None:
    unknown = sorted(set(table) - allowed)
    if unknown:
        raise VoiceFormatError(f"{title!r}: unknown key {unknown[0]!r}{where}")


def _texts(value: object, title: str, name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise VoiceFormatError(f"{title!r}: {name} must be a list of text")
    return tuple(value)


def _bool(table: dict[str, Any], key: str, title: str) -> bool | None:
    """A key that's true or false, or None where it isn't given."""
    value = table.get(key)
    if value is not None and type(value) is not bool:
        raise VoiceFormatError(f"{title!r}: {key} must be true or false")
    return value


def _read_rule(table: dict[str, Any], title: str) -> RuleData:
    _only(table, {"pinned", "banned", "evidence"}, title)
    banned: list[Banned] = []
    evidence = Evidence()
    try:
        raw_banned = table.get("banned", [])
        if not isinstance(raw_banned, list) or not all(
            isinstance(entry, dict) for entry in raw_banned
        ):
            raise VoiceFormatError(f"{title!r}: banned entries must be tables, each [[banned]]")
        banned = [_read_banned(entry, title) for entry in raw_banned]
        if "evidence" in table:
            raw = table["evidence"]
            if not isinstance(raw, dict):
                raise VoiceFormatError(f"{title!r}: evidence must be a table")
            _only(raw, {"for", "against", "own"}, title, " in the evidence")
            evidence = Evidence(
                supporting=raw.get("for", 0), against=raw.get("against", 0), own=raw.get("own", 0)
            )
    except VoiceFormatError:
        raise
    except ValueError as error:
        raise VoiceFormatError(f"{title!r}: {error}") from error
    return RuleData(pinned=_bool(table, "pinned", title), banned=tuple(banned), evidence=evidence)


def _read_banned(raw: dict[str, Any], title: str) -> Banned:
    for key in ("pinned", "evidence"):
        if key in raw:
            raise VoiceFormatError(
                f"{title!r}: {key} goes before the first [[banned]] entry; TOML reads any key "
                "after one as part of it"
            )
    _only(raw, {"word", "pattern", "description", "examples", "alternatives"}, title, " in banned")
    for key in ("pattern", "description"):
        if key in raw and not isinstance(raw[key], str):
            raise VoiceFormatError(f"{title!r}: {key} must be text")
    return Banned(
        words=_one_or_more(raw, "word", title),
        pattern=raw.get("pattern"),
        description=raw.get("description"),
        examples=_one_or_more(raw, "examples", title),
        alternatives=_one_or_more(raw, "alternatives", title),
    )


def _one_or_more(raw: dict[str, Any], key: str, title: str) -> tuple[str, ...]:
    """A key that holds one text or a list of them."""
    value = raw.get(key, [])
    return (value,) if isinstance(value, str) else _texts(value, title, key)


def _read_claim(table: dict[str, Any], title: str) -> ClaimData:
    _only(table, {"pinned", "unifies"}, title)
    unifies = _texts(table.get("unifies", []), title, "unifies")
    if any(not rule for rule in unifies):
        raise VoiceFormatError(f"{title!r}: unifies must name rules")
    return ClaimData(pinned=_bool(table, "pinned", title), unifies=unifies)


def _string(value: str) -> str:
    """A TOML basic string holding only printable ASCII, every other character escaped."""
    out = ['"']
    for char in value:
        code = ord(char)
        if char in '"\\':
            out.append("\\" + char)
        elif 0x20 <= code < 0x7F:
            out.append(char)
        elif code <= 0xFFFF:
            out.append(f"\\u{code:04X}")
        else:
            out.append(f"\\U{code:08X}")
    out.append('"')
    return "".join(out)


def _list(values: tuple[str, ...]) -> str:
    return "[" + ", ".join(_string(value) for value in values) + "]"


def _write_rule(data: RuleData, nl: str) -> str:
    lines = []
    if data.pinned is not None:
        lines.append(f"pinned = {'true' if data.pinned else 'false'}")
    if data.evidence != Evidence():
        own = f", own = {data.evidence.own}" if data.evidence.own else ""
        lines.append(
            f"evidence = {{ for = {data.evidence.supporting}, "
            f"against = {data.evidence.against}{own} }}"
        )
    for entry in data.banned:
        if lines:
            lines.append("")
        lines.append("[[banned]]")
        if entry.words:
            word = _string(entry.words[0]) if len(entry.words) == 1 else _list(entry.words)
            lines.append(f"word = {word}")
        if entry.pattern is not None:
            lines.append(f"pattern = {_string(entry.pattern)}")
        if entry.description is not None:
            lines.append(f"description = {_string(entry.description)}")
        if entry.examples:
            lines.append(f"examples = {_list(entry.examples)}")
        if entry.alternatives:
            lines.append(f"alternatives = {_list(entry.alternatives)}")
    return "".join(line + nl for line in lines)


def _write_claim(data: ClaimData, nl: str) -> str:
    lines = []
    if data.pinned is not None:
        lines.append(f"pinned = {'true' if data.pinned else 'false'}")
    if data.unifies:
        lines.append(f"unifies = {_list(data.unifies)}")
    return "".join(line + nl for line in lines)


RULES = Format(read=_read_rule, write=_write_rule, default=RuleData())
CLAIMS = Format(read=_read_claim, write=_write_claim, default=ClaimData())


def parse_rules(text: str) -> Document[RuleData]:
    """Read `WritingStyle.md`: the voice's rules."""
    return parse_document(text, RULES)


def parse_essence(text: str) -> Document[ClaimData]:
    """Read `Essence.md`: the claims about what the voice is."""
    return parse_document(text, CLAIMS)
