"""Reading a reason: what the reason a person gave for their edits means for learning the voice.

A reason is tags, words or both. Two tags settle it in code: `this-once` says the edits hold only
this once, and `fact` that they fixed a fact; either way they teach nothing about how the person
writes, and they're a one-off. Words are the model's to read, unless the voice switches reading
off or there's no model to ask; unread, they stay with the pairs as a note.

The model takes the reason as one of four:

- a one-off, as the two tags are
- a rule: the reason states one for the person's writing, all of it or one kind of it. A rule
  stated graduates on this one instance, since the person said it: it's added at the end of the
  voice's rules, in their words as far as they go, with the date. A reason that says what a rule
  already says names that rule, and adds nothing
- a note: it explains the edits without stating a rule, and goes with them as they're learned from
- unclear: whether it holds only this once or always can't be told. The model writes the question
  to ask the person, and the edits wait for the answer

An answer to a question is read the same way, with the question it answers, and without "unclear":
it was the answer. An answer to a question about a rule an edit broke has a fifth choice, against:
the rule is wrong, or wrong here, and it counts once more against the rule.

A rule is named by its title, without its number and in any case. One the voice has already gains
any word the reason bans that it didn't. The model sees the reason, the edits (`EDITS_SHOWN` of them
at most) and the voice's rules as the person wrote them. What it answers is checked before anything
is done with it; an answer that can't be used is an error, as a model that fails is.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import StrEnum
from typing import Any

from voice_learner.core.documents import Banned, Document, RuleData
from voice_learner.core.pairs import Reason
from voice_learner.core.voice import Voice
from voice_learner.core.writing import tagged
from voice_learner.ports.model import Model, ModelError, Usage

ONE_OFF_TAGS = frozenset({"this-once", "fact"})
# The context key a pair keeps the model's reading of its reason under.
READ_AS = "read_as"
EDITS_SHOWN = 20
# A title's number and heading marks, as a model may give them back.
NUMBERED = re.compile(r"^[#\s]*(?:\d+[.)]\s*)?|[\s#]+$")

READER = (
    "You read the reason a person gave for edits they made to text written in their voice, and "
    "say what it means for learning how they write. Answer with one JSON object, alone."
)

READ = """\
The person made these edits:

{edits}

and {gave}:

{reason}
{rules}
Say which of these the reason is, as the JSON object shown:

- "one-off": the edits hold only this once, or fix a fact or a mistake, and say nothing about \
how the person writes. {{"reading": "one-off"}}
- "rule": the reason states a rule for the person's writing, all of it or one kind of it \
("always", "never", "in board papers"). {{"reading": "rule", "title": ..., "rule": ..., \
"restates": ..., "banned": [...]}}. "title" is a short title for the rule, in title case, with no \
number. "rule" states it in one to three sentences, in the person's words as far as they go. \
"restates" is the title of the rule above that already says the same, or null. "banned" lists the \
words or phrases the rule bans, each {{"word": ..., "alternatives": [...]}} with what the person \
wrote instead, or is empty.
- "note": the reason explains the edits without stating a rule: the tone, the length, a better \
word, the audience. {{"reading": "note"}}
{choice}"""

UNCLEAR = """\
- "unclear": you can't tell whether the reason holds only this once or always. \
{"reading": "unclear", "question": ...}, the question asking the person which, in one sentence.
"""

AGAINST = """\
- "against": the answer says the rule {rule} is wrong, or wrong here. {{"reading": "against"}}
"""


class Reading(StrEnum):
    """How a reason was taken."""

    ONE_OFF = "one-off"
    RULE = "rule"
    NOTE = "note"
    UNCLEAR = "unclear"
    AGAINST = "against"


@dataclass(frozen=True, slots=True)
class Read:
    """A reason as taken, and what it asks for.

    `by_model` says the model read it. `rule` names the rule it states, or counts against. `rules`
    are the voice's rules changed by it, to be saved, or None when they stay as they are; `added`
    says they hold a new rule. `question` is what an unclear reason asks the person. `usage` is
    what the reading used.
    """

    reading: Reading
    by_model: bool = False
    rule: str | None = None
    rules: Document[RuleData] | None = None
    added: bool = False
    question: str | None = None
    usage: Usage = field(default_factory=Usage)


class ReadingError(Exception):
    """A reason the model couldn't read, or read into something that can't be used."""

    def __init__(self, message: str, *, usage: Usage | None = None) -> None:
        """Keep what the model used getting there."""
        super().__init__(message)
        self.usage = usage if usage is not None else Usage()


def unread(reason: Reason) -> Read:
    """A reason as taken without the model: a one-off by its tags, or a note."""
    return Read(Reading.ONE_OFF if reason.tags & ONE_OFF_TAGS else Reading.NOTE)


def read_reason(
    reason: Reason,
    edits: Sequence[tuple[str, str]],
    *,
    voice: Voice,
    model: Model | None,
    now: datetime,
    asked: str | None = None,
    broken: str | None = None,
) -> Read:
    """Take a reason for the edits, each a before and an after, in the voice as it stands.

    `asked` is the question the reason answers, if it's an answer to one, and `broken` the title of
    the rule that question is about, if it's about one.
    """
    if reason.tags & ONE_OFF_TAGS or reason.text is None or model is None:
        return unread(reason)
    if not voice.settings.read_reasons:
        return unread(reason)
    if asked is None:
        choice = UNCLEAR
    else:
        choice = AGAINST.format(rule=json.dumps(broken)) if broken is not None else ""
    prompt = READ.format(
        edits=_edits(edits),
        gave="gave this reason for them" if asked is None else _asked(asked),
        reason=tagged("reason", _said(reason)),
        rules=_rules(voice),
        choice=choice,
    )
    try:
        completion = model.complete(system=READER, prompt=prompt)
    except ModelError as error:
        raise ReadingError(f"the reason couldn't be read: {error}", usage=error.usage) from error
    try:
        return _taken(completion.text, voice, now, asked is not None, broken, completion.usage)
    except ValueError as error:
        raise ReadingError(
            f"the model's reading of the reason can't be used: {error}", usage=completion.usage
        ) from error


def _asked(question: str) -> str:
    return f"was asked about them:\n\n{tagged('question', question)}\n\nThis is the answer"


def _said(reason: Reason) -> str:
    tags = f"\nTagged: {', '.join(sorted(reason.tags))}" if reason.tags else ""
    return f"{reason.text}{tags}"


def _edits(edits: Sequence[tuple[str, str]]) -> str:
    shown = [
        tagged("before", before or "(nothing: the paragraph was added)")
        + "\n"
        + tagged("after", after or "(nothing: the paragraph was cut)")
        for before, after in edits[:EDITS_SHOWN]
    ]
    more = len(edits) - EDITS_SHOWN
    if more > 0:
        shown.append(f"... and {more} more like them.")
    return tagged("edits", "\n\n".join(shown))


def _rules(voice: Voice) -> str:
    text = voice.rules.without_blocks().strip()
    return f"\nThe voice's rules as they stand:\n\n{tagged('rules', text)}\n" if text else ""


def _taken(
    text: str, voice: Voice, now: datetime, answering: bool, broken: str | None, usage: Usage
) -> Read:
    """The reading the model answered, checked; a ValueError says what's wrong with it."""
    data = _object(text)
    reading = data.get("reading")
    if reading == Reading.UNCLEAR and answering:
        reading = Reading.NOTE
    if reading in (Reading.ONE_OFF, Reading.NOTE):
        return Read(Reading(reading), by_model=True, usage=usage)
    if reading == Reading.UNCLEAR:
        question = _text(data, "question")
        return Read(Reading.UNCLEAR, by_model=True, question=question, usage=usage)
    if reading == Reading.AGAINST and broken is not None:
        return _against(voice, broken, usage)
    if reading != Reading.RULE:
        raise ValueError(f"{reading!r} isn't a reading")
    title, rule = _bare(_text(data, "title")), _text(data, "rule")
    restates = data.get("restates")
    if restates is not None and not isinstance(restates, str):
        raise ValueError("restates must be a rule's title or null")
    banned = tuple(_banned(entry) for entry in _list(data.get("banned"), "banned"))
    for named in (restates, title):
        found = _section(voice, named)
        if found is not None:
            return _restated(voice, found, banned, usage)
    if not voice.rules.takes_sections():
        raise ReadingError(
            "WritingStyle.md ends inside a code block left open, and takes no new rule until it's "
            "closed",
            usage=usage,
        )
    body = f"{rule}\n\nStated {now.date().isoformat()}."
    rules = voice.rules.with_section(title, body, RuleData(banned=banned))
    return Read(Reading.RULE, by_model=True, rule=title, rules=rules, added=True, usage=usage)


def _against(voice: Voice, broken: str, usage: Usage) -> Read:
    """An answer against the rule asked about: one more pair against it, if it's still there."""
    title = _section(voice, broken)
    if title is None:
        return Read(Reading.AGAINST, by_model=True, usage=usage)
    data = voice.rules.section(title).data
    evidence = replace(data.evidence, against=data.evidence.against + 1)
    rules = voice.rules.with_data(title, replace(data, evidence=evidence))
    return Read(Reading.AGAINST, by_model=True, rule=title, rules=rules, usage=usage)


def _restated(voice: Voice, title: str, banned: tuple[Banned, ...], usage: Usage) -> Read:
    """A rule the voice has, with any word the reason bans that it didn't."""
    data = voice.rules.section(title).data
    known = {word.casefold() for entry in data.banned for word in entry.words}
    new = tuple(entry for entry in banned if entry.words[0].casefold() not in known)
    rules = voice.rules.with_data(title, replace(data, banned=data.banned + new)) if new else None
    return Read(Reading.RULE, by_model=True, rule=title, rules=rules, usage=usage)


def _section(voice: Voice, name: str | None) -> str | None:
    """The title of the rule a name means: its title without a number, in any case."""
    if name is None:
        return None
    wanted = _bare(name).casefold()
    return next(
        (section.title for section in voice.rules.sections if section.title.casefold() == wanted),
        None,
    )


def _bare(title: str) -> str:
    """A title without the number or the heading marks a model may give it."""
    return NUMBERED.sub("", title).strip()


def _object(text: str) -> dict[str, Any]:
    """The JSON object in a reply, a code fence around it allowed."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
    try:
        data = json.loads(text)
    except (ValueError, RecursionError) as error:
        raise ValueError("the reply isn't JSON") from error
    if not isinstance(data, dict):
        raise ValueError("the reply isn't a JSON object")
    return data


def _text(data: dict[str, Any], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be text")
    return _utf8(value.strip(), key)


def _utf8(value: str, what: str) -> str:
    """The text, refused if it can't be written: a lone surrogate, half an emoji."""
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ValueError(f"{what} isn't valid Unicode text") from error
    return value


def _list(value: object, what: str) -> list[object]:
    """A list the model gave, null read as empty."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{what} must be a list")
    return value


def _banned(entry: object) -> Banned:
    if not isinstance(entry, dict):
        raise ValueError("each banned entry must be an object")
    unknown = sorted(set(entry) - {"word", "alternatives"})
    if unknown:
        raise ValueError(f"unknown key {unknown[0]!r} in a banned entry")
    word = entry.get("word")
    if not isinstance(word, str) or not word.strip():
        raise ValueError("a banned entry's word must be text")
    alternatives = _list(entry.get("alternatives"), "a banned entry's alternatives")
    if not all(isinstance(alternative, str) for alternative in alternatives):
        raise ValueError("a banned entry's alternatives must be a list of text")
    return Banned(
        words=(_utf8(word.strip(), "a banned word"),),
        alternatives=tuple(_utf8(str(alt).strip(), "an alternative") for alt in alternatives),
    )
