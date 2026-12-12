"""Judging: the model's verdicts on the texts of the record, for the rules code can't check.

Code counts a rule's evidence from what `check` finds, and `check` finds banned words and patterns.
The rest is the model's to judge: a rule that bans nothing code can find, prose alone, is judged as
written, and a rule's loose patterns are judged by their descriptions and examples, with code
finding the rule's words beside them. The question is the same one code answers: does this text
break the rule?

The model is asked once per edit, about the text before and the text after together, and once per
paragraph of the person's own writing, about every judged rule it hasn't answered for that text; the
rules sit in the system prompt, the same for every call, where the model caches them. Each verdict
is kept as a judgment, one per text and rule, in `judgments.jsonl`, and a recount counts from the
judgments without asking again. A judgment names the text by a hash of it, and the rule by its title
and a hash of what the model was shown of it: a rule whose prose or loose patterns change is judged
again, and its counts start over.

How many edits and paragraphs one recount asks about is the voice's `judgments` setting; 0 switches
the judging off. The edits come first, the newest first, then the paragraphs of the samples. A model
that fails, or answers in a form that can't be read, ends the judging for this recount, with nothing
kept from that call; the rest wait for the next.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from voice_learner.core.evidence import Sample, key
from voice_learner.core.pairs import ID_LENGTH, Pair
from voice_learner.core.reasons import bare_title, json_object
from voice_learner.core.voice import Voice
from voice_learner.core.writing import tagged
from voice_learner.ports.model import Model, ModelError, Usage

FORMAT_VERSION = 1
FIELDS = frozenset({"v", "id", "text", "rule", "about", "breaks", "at"})

JUDGE = (
    "You judge whether a text breaks the rules of one person's writing voice. The rules below are "
    "in the person's own words. A text breaks a rule when it does what the rule says not to do, or "
    "leaves undone what the rule says to do, in the text itself; a rule that doesn't bear on the "
    "text isn't broken by it. Answer with one JSON object, alone."
)

LOOSE = "Only its loose patterns, which plain code can't find:"

EDIT = """\
An edit the person made to a draft: the text before, and the text after.

{before}
{after}

For each of these rules, say whether the text before breaks it, and whether the text after does, \
as {{"<title>": {{"before": true or false, "after": true or false}}, ...}}, one entry per rule, \
with these titles:

{titles}"""

TEXT = """\
A paragraph of text.

{text}

For each of these rules, say whether the text breaks it, as {{"<title>": true or false, ...}}, one \
entry per rule, with these titles:

{titles}"""


class JudgmentFormatError(ValueError):
    """A line that can't be read as a judgment, and why."""


@dataclass(frozen=True, slots=True)
class Judgment:
    """The model's verdict on one text against one rule: whether the text breaks it.

    `text` is the text's hash (`key`), `rule` the rule's title, and `about` the hash of what the
    model was shown of the rule: a rule rewritten is judged again.
    """

    text: str
    rule: str
    about: str
    breaks: bool
    at: datetime

    def __post_init__(self) -> None:
        """Refuse a record that couldn't be read back, and keep the time in UTC."""
        for name in ("text", "rule", "about"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"a judgment needs its {name}")
        if type(self.breaks) is not bool:
            raise ValueError("breaks must be true or false")
        if not isinstance(self.at, datetime) or self.at.utcoffset() is None:
            raise ValueError("at needs a time zone")
        try:
            object.__setattr__(self, "at", self.at.astimezone(UTC))
        except OverflowError as error:
            raise ValueError("at is out of range once it's in UTC") from error

    @property
    def id(self) -> str:
        """The record's id: the text, the rule as shown, and the verdict; not when it was given."""
        content = {"text": self.text, "rule": self.rule, "about": self.about, "breaks": self.breaks}
        canonical = json.dumps(content, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode()).hexdigest()[:ID_LENGTH]


@dataclass(frozen=True, slots=True)
class Shown:
    """What the model is shown of a rule it judges, and the hash a judgment names it by."""

    text: str
    about: str


def judged_rules(voice: Voice) -> dict[str, Shown]:
    """The rules the model judges, by title: prose alone, or the loose patterns of a rule.

    A rule with a banned word or pattern is code's, except for its loose patterns; one with nothing
    banned is the model's as written. A rule with nothing banned and no prose is nobody's.
    """
    shown: dict[str, Shown] = {}
    for section in voice.rules.sections:
        loose = [entry for entry in section.data.banned if entry.kind == "loose"]
        if loose:
            lines = [
                f"- {_line(entry.description or '')}, as in "
                + ", ".join(json.dumps(example, ensure_ascii=False) for example in entry.examples)
                for entry in loose
            ]
            body = LOOSE + "\n\n" + "\n".join(lines)
        elif section.data.banned:
            continue
        else:
            body = _body(section.without_block())
            if not body:
                continue
        shown[section.title] = Shown(f"## {section.title}\n\n{body}", key(body))
    return shown


def valid(judgments: Iterable[Judgment], shown: Mapping[str, Shown]) -> dict[tuple[str, str], bool]:
    """The verdicts that still hold, by text hash and rule: those about the rules as they stand.

    The first verdict on a text and a rule is the one kept; the model isn't asked twice.
    """
    kept: dict[tuple[str, str], bool] = {}
    for judgment in judgments:
        rule = shown.get(judgment.rule)
        if rule is not None and rule.about == judgment.about:
            kept.setdefault((judgment.text, judgment.rule), judgment.breaks)
    return kept


@dataclass(frozen=True, slots=True)
class Item:
    """One thing to ask the model about: an edit's two texts, or one text, and the rules for it.

    `before` is None for one text alone: a paragraph of the person's own writing, or the one text
    of an edit the model has yet to judge.
    """

    before: str | None
    after: str
    rules: tuple[str, ...]


def pending(
    voice: Voice,
    pairs: Iterable[Pair],
    samples: Iterable[Sample],
    judged: Mapping[tuple[str, str], bool],
) -> list[Item]:
    """What the model has yet to judge: the edits, the newest first, then the samples' paragraphs.

    An edit is its texts not yet judged against every judged rule, cut pairs and repeats left out;
    a paragraph of own writing is judged alone. A text that two items share is asked about by the
    first of them alone. The `judged` verdicts are those that still hold.
    """
    titles = tuple(judged_rules(voice))
    if not titles:
        return []
    claimed: set[tuple[str, str]] = set(judged)

    def waiting(text: str) -> tuple[str, ...]:
        return tuple(title for title in titles if (key(text), title) not in claimed)

    def claim(text: str, rules: tuple[str, ...]) -> None:
        claimed.update((key(text), title) for title in rules)

    items: list[Item] = []
    seen: set[tuple[str, str]] = set()
    for pair in sorted(pairs, key=lambda pair: pair.recorded_at, reverse=True):
        edit = (pair.before, pair.after)
        if edit in seen or not pair.after:
            continue
        seen.add(edit)
        before_rules = waiting(pair.before) if pair.before else ()
        after_rules = waiting(pair.after)
        rules = tuple(title for title in titles if title in before_rules or title in after_rules)
        if before_rules and after_rules:
            items.append(Item(pair.before, pair.after, rules))
        elif rules:
            items.append(Item(None, pair.after if after_rules else pair.before, rules))
        claim(pair.before, before_rules)
        claim(pair.after, after_rules)
    for sample in samples:
        for paragraph in sample.paragraphs():
            if ("", paragraph) in seen:
                continue
            seen.add(("", paragraph))
            rules = waiting(paragraph)
            if rules:
                items.append(Item(None, paragraph, rules))
                claim(paragraph, rules)
    return items


@dataclass(frozen=True, slots=True)
class Judged:
    """What a round of judging did: the verdicts, how many items it finished, and what it used.

    `failed` says why it stopped early, when it did: the model failed, or answered in a form that
    can't be read. The items after `done` wait for the next round.
    """

    judgments: tuple[Judgment, ...]
    done: int
    usage: Usage = field(default_factory=Usage)
    failed: str | None = None


def judge(
    voice: Voice,
    items: Sequence[Item],
    model: Model,
    *,
    judged: Mapping[tuple[str, str], bool],
    at_most: int,
    now: datetime,
) -> Judged:
    """Ask the model about up to `at_most` items, one call each, and return its new verdicts.

    An edit is asked about the rules either of its texts waits on; a verdict on a text and a rule
    the model gave before (`judged`), or earlier in this round, is dropped, not replaced.
    """
    shown = judged_rules(voice)
    system = JUDGE + "\n\n" + tagged("rules", "\n\n".join(rule.text for rule in shown.values()))
    judgments: list[Judgment] = []
    given: set[tuple[str, str]] = set(judged)
    usage = Usage()
    for done, item in enumerate(items[:at_most]):
        what = "a paragraph" if item.before is None else "an edit"
        try:
            completion = model.complete(system=system, prompt=_prompt(item))
        except ModelError as error:
            message = f"the model couldn't judge {what}: {error}"
            return Judged(tuple(judgments), done, usage + error.usage, message)
        usage += completion.usage
        try:
            verdicts = _verdicts(completion.text, item)
        except ValueError as error:
            message = f"the model's verdict on {what} can't be read: {error}"
            return Judged(tuple(judgments), done, usage, message)
        for text, title, breaks in verdicts:
            if (key(text), title) not in given:
                given.add((key(text), title))
                judgments.append(Judgment(key(text), title, shown[title].about, breaks, now))
    return Judged(tuple(judgments), min(len(items), at_most), usage)


def judgment_to_line(judgment: Judgment) -> str:
    """Write a judgment as one line of judgments.jsonl, with no newline at the end."""
    record = {
        "v": FORMAT_VERSION,
        "id": judgment.id,
        "text": judgment.text,
        "rule": judgment.rule,
        "about": judgment.about,
        "breaks": judgment.breaks,
        "at": judgment.at.isoformat(),
    }
    return json.dumps(record, ensure_ascii=False)


def judgment_from_line(line: str) -> Judgment:
    """Read one line of judgments.jsonl, refusing anything that isn't a judgment as written."""
    try:
        record = json.loads(line)
    except (ValueError, RecursionError) as error:
        raise JudgmentFormatError("not valid JSON") from error
    if not isinstance(record, dict):
        raise JudgmentFormatError("a judgment is a JSON object")
    version = record.get("v")
    if type(version) is not int or version != FORMAT_VERSION:
        raise JudgmentFormatError(f"format version {version!r} isn't one this reads")
    unknown = sorted(set(record) - FIELDS)
    if unknown:
        raise JudgmentFormatError(f"unknown field {unknown[0]!r}")
    for name in ("text", "rule", "about", "at"):
        if not isinstance(record.get(name), str):
            raise JudgmentFormatError(f"field {name!r} must be text")
    breaks = record.get("breaks")
    if type(breaks) is not bool:
        raise JudgmentFormatError("breaks must be true or false")
    try:
        at = datetime.fromisoformat(record["at"])
    except ValueError as error:
        raise JudgmentFormatError(f"at {record['at']!r} isn't an ISO time") from error
    try:
        judgment = Judgment(record["text"], record["rule"], record["about"], breaks, at)
    except ValueError as error:
        raise JudgmentFormatError(str(error)) from error
    if record.get("id") != judgment.id:
        raise JudgmentFormatError(
            f"id {record.get('id')!r} doesn't match the record ({judgment.id}): "
            "it isn't edited by hand"
        )
    return judgment


def _body(section: str) -> str:
    """A section's prose without its heading line, on one kind of line ending, trimmed."""
    text = section.replace("\r\n", "\n")
    return text.split("\n", 1)[1].strip() if "\n" in text else ""


def _line(text: str) -> str:
    return " ".join(text.split())


def _prompt(item: Item) -> str:
    titles = "\n".join(f"- {title}" for title in item.rules)
    if item.before is None:
        return TEXT.format(text=tagged("text", item.after), titles=titles)
    return EDIT.format(
        before=tagged("before", item.before), after=tagged("after", item.after), titles=titles
    )


def _verdicts(text: str, item: Item) -> list[tuple[str, str, bool]]:
    """The verdicts the model answered, one per rule asked, as (text, rule, breaks)."""
    data = json_object(text)
    given = {bare_title(name).casefold(): value for name, value in data.items()}
    verdicts: list[tuple[str, str, bool]] = []
    for title in item.rules:
        if title.casefold() not in given:
            raise ValueError(f"no verdict on {title!r}")
        value: Any = given[title.casefold()]
        if item.before is None:
            verdicts.append((item.after, title, _bool(value, title)))
            continue
        if not isinstance(value, dict) or set(value) != {"before", "after"}:
            raise ValueError(f"the verdict on {title!r} must say before and after")
        verdicts.append((item.before, title, _bool(value["before"], title)))
        verdicts.append((item.after, title, _bool(value["after"], title)))
    return verdicts


def _bool(value: object, title: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"the verdict on {title!r} must be true or false")
    return value
