"""Preferences: what an edit given with no reason shows about how the person writes.

A reason says what an edit teaches. An edit with none is put to the model, which states the
preferences it shows: something that would hold in the person's next text, on another subject. Word
swaps are left to code (`voice_learner.core.swaps`), and what the voice's rules say already to the
rules. Most edits show few preferences or none, and the model may answer with none.

The same preference comes back in other words each time, and matching its wording would never count
it twice. The model sees the preferences on record with the edits, and names one an edit shows
again by its label (P1, P2...), which can't be mistaken for a rule's number. An edit can go against
one too. A new preference takes the title and the statement the model gave it first, and is known by
the title from then on, in any case.

What the model said about each batch of edits is kept as one inference in `preferences.jsonl`: the
edits it read, and the preferences they showed, each with the edits that show it. An edit is read
once, whether it showed anything or not. The counts come from the whole record every time, as the
evidence does: a preference counts once a learn, however many of its edits show it, less the learns
that go against it. One edit, the same text before and after, counts in the earliest learn that
holds it. An edit the learner stops learning from stops counting.

How many calls one recount makes is the voice's `inferences` setting, the newest learns first; 0
switches inferring off. A reply that can't be used keeps nothing, and its edits are read again at
the next recount; a model that fails ends the round.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from voice_learner.core.pairs import ID_LENGTH, Pair
from voice_learner.core.reasons import bare_title, json_object
from voice_learner.core.swaps import by_learn
from voice_learner.core.voice import Voice
from voice_learner.core.writing import tagged
from voice_learner.ports.model import Model, ModelError, Usage

# The most edits one call reads; a learn with more takes more calls.
EDITS_SHOWN = 20
# A preference on record as the model is shown it and names it.
LABEL = re.compile(r"P([1-9][0-9]*)")
FORMAT_VERSION = 1
FIELDS = frozenset({"v", "id", "pairs", "showings", "at"})
SHOWING_FIELDS = frozenset({"title", "rule", "pairs", "against"})

INFERRER = (
    "You read the edits a person made to drafts written for them, and say what the edits show "
    "about how that person writes. Answer with one JSON object, alone."
)

INFER = """\
The person made these edits, and gave no reason for them:

{edits}
{known}
State each preference for writing that the edits show: something that would hold in this person's \
next text, on another subject. Leave out:

- a fact, a name or a number put right, and a change that only makes sense in this text
- one word swapped for another, which is counted elsewhere
- what the voice's rules say already

A preference on record that an edit shows again, in whatever words, is named by its label and \
not stated anew. One that an edit goes against is named with "against" true. A rule is never \
named. Most edits show few preferences or none; an empty list is a good answer.

{{"preferences": [{{"recorded": ..., "title": ..., "rule": ..., "edits": [...], \
"against": ...}}]}}

"recorded" is the label of the preference on record, such as "P1", or null for a new one. A new \
one has a "title", short, in title case, and a "rule" that states it as an instruction in one or \
two sentences; one on record needs neither. "edits" lists the numbers of the edits that show it. \
"against" is true when they go against a preference on record, and false otherwise."""


class PreferenceFormatError(ValueError):
    """A line that can't be read as an inference, and why."""


@dataclass(frozen=True, slots=True)
class Showing:
    """One preference a batch of edits shows, or goes against, and the ids of those edits."""

    title: str
    rule: str
    pairs: tuple[str, ...]
    against: bool = False

    def __post_init__(self) -> None:
        """Refuse a showing that couldn't be read back."""
        for name in ("title", "rule"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"a preference needs its {name}")
        if not self.pairs:
            raise ValueError("a preference needs the edits that show it")
        if type(self.against) is not bool:
            raise ValueError("against must be true or false")


@dataclass(frozen=True, slots=True)
class Inference:
    """What the model said about one batch of edits: the edits it read and what they show."""

    pairs: tuple[str, ...]
    showings: tuple[Showing, ...]
    at: datetime

    def __post_init__(self) -> None:
        """Refuse a record that couldn't be read back, and keep the time in UTC."""
        if not self.pairs or not all(isinstance(key, str) and key for key in self.pairs):
            raise ValueError("an inference needs the edits it read")
        if any(set(showing.pairs) - set(self.pairs) for showing in self.showings):
            raise ValueError("a preference names an edit the inference didn't read")
        if not isinstance(self.at, datetime) or self.at.utcoffset() is None:
            raise ValueError("at needs a time zone")
        try:
            object.__setattr__(self, "at", self.at.astimezone(UTC))
        except OverflowError as error:
            raise ValueError("at is out of range once it's in UTC") from error

    @property
    def id(self) -> str:
        """The record's id: the edits and what they show; not when they were read."""
        canonical = json.dumps(_content(self), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode()).hexdigest()[:ID_LENGTH]


@dataclass(frozen=True, slots=True)
class Preference:
    """A preference on record, and how many learns show it and go against it.

    `pairs` are the ids of the edits that show it, the earliest first.
    """

    title: str
    rule: str
    shown: int
    against: int
    pairs: tuple[str, ...]

    @property
    def net(self) -> int:
        """How many learns show it, less how many go against it."""
        return self.shown - self.against


@dataclass(frozen=True, slots=True)
class Inferred:
    """What a round of inferring did: its records, the batches finished, and what it used.

    `failed` says what went wrong, when something did; the batches not finished wait for the next
    round.
    """

    inferences: tuple[Inference, ...]
    done: int
    usage: Usage = field(default_factory=Usage)
    failed: str | None = None


def pending(inferences: Iterable[Inference], pairs: Iterable[Pair]) -> list[tuple[Pair, ...]]:
    """The edits the model has yet to read, a learn at a time, the newest learn first.

    A learn with more than `EDITS_SHOWN` edits waiting is read in batches.
    """
    read = {key for inference in inferences for key in inference.pairs}
    batches: list[tuple[Pair, ...]] = []
    for learn in reversed(by_learn(pairs)):
        waiting = [pair for pair in learn if pair.id not in read]
        batches += [
            tuple(waiting[start : start + EDITS_SHOWN])
            for start in range(0, len(waiting), EDITS_SHOWN)
        ]
    return batches


def tally(inferences: Iterable[Inference], pairs: Iterable[Pair]) -> list[Preference]:
    """The preferences the pairs show, each with its counts, the highest net first.

    An edit more than one inference read counts as the first one read it. A preference no learn
    shows any longer is left out.
    """
    learn_of = {
        pair.id: (number, place)
        for number, learn in enumerate(by_learn(pairs))
        for place, pair in enumerate(learn)
    }
    stated: dict[str, Showing] = {}
    shown: dict[str, set[str]] = {}
    against: dict[str, set[str]] = {}
    read: set[str] = set()
    for inference in inferences:
        fresh = set(inference.pairs) - read
        read |= fresh
        for showing in inference.showings:
            name = showing.title.casefold()
            stated.setdefault(name, showing)
            counted = {key for key in showing.pairs if key in fresh and key in learn_of}
            (against if showing.against else shown).setdefault(name, set()).update(counted)
    found = [
        Preference(
            showing.title,
            showing.rule,
            len({learn_of[key][0] for key in shown[name]}),
            len({learn_of[key][0] for key in against.get(name, set())}),
            tuple(sorted(shown[name], key=lambda key: learn_of[key])),
        )
        for name, showing in stated.items()
        if shown.get(name)
    ]
    return sorted(found, key=lambda preference: (-preference.net, preference.title))


def infer(
    voice: Voice,
    batches: Sequence[tuple[Pair, ...]],
    known: Iterable[Preference],
    model: Model,
    *,
    at_most: int,
    now: datetime,
) -> Inferred:
    """Ask the model what up to `at_most` batches of edits show, one call each.

    `known` are the preferences on record the edits may show again, less those that are rules now;
    one a call states is known to the calls after it. A reply that can't be used leaves its batch
    waiting and goes on to the next.
    """
    rules = voice.rules.without_blocks().strip()
    system = INFERRER
    if rules:
        system += "\n\nThe voice's rules as they stand:\n\n" + tagged("rules", rules)
    ruled = {section.title.casefold() for section in voice.rules.sections}
    record = {
        preference.title.casefold(): (preference.title, preference.rule)
        for preference in known
        if preference.title.casefold() not in ruled
    }
    inferences: list[Inference] = []
    usage = Usage()
    failed: str | None = None
    for batch in batches[:at_most]:
        listed = list(record.values())
        try:
            completion = model.complete(system=system, prompt=_prompt(batch, listed))
        except ModelError as error:
            usage += error.usage
            failed = f"the model couldn't read what the edits show: {error}"
            break
        usage += completion.usage
        try:
            showings = _showings(completion.text, batch, listed, ruled)
        except ValueError as error:
            failed = f"what the model said the edits show can't be used: {error}"
            continue
        for showing in showings:
            record.setdefault(showing.title.casefold(), (showing.title, showing.rule))
        inferences.append(Inference(tuple(pair.id for pair in batch), showings, now))
    return Inferred(tuple(inferences), len(inferences), usage, failed)


def inference_to_line(inference: Inference) -> str:
    """Write an inference as one line of preferences.jsonl, with no newline at the end."""
    record = {
        "v": FORMAT_VERSION,
        "id": inference.id,
        **_content(inference),
        "at": inference.at.isoformat(),
    }
    return json.dumps(record, ensure_ascii=False)


def inference_from_line(line: str) -> Inference:
    """Read one line of preferences.jsonl, refusing anything that isn't an inference as written."""
    try:
        record = json.loads(line)
    except (ValueError, RecursionError) as error:
        raise PreferenceFormatError("not valid JSON") from error
    if not isinstance(record, dict):
        raise PreferenceFormatError("an inference is a JSON object")
    version = record.get("v")
    if type(version) is not int or version != FORMAT_VERSION:
        raise PreferenceFormatError(f"format version {version!r} isn't one this reads")
    unknown = sorted(set(record) - FIELDS)
    if unknown:
        raise PreferenceFormatError(f"unknown field {unknown[0]!r}")
    showings = record.get("showings")
    if not isinstance(showings, list):
        raise PreferenceFormatError("showings must be a list")
    if not isinstance(record.get("at"), str):
        raise PreferenceFormatError("at must be text")
    try:
        at = datetime.fromisoformat(record["at"])
    except ValueError as error:
        raise PreferenceFormatError(f"at {record['at']!r} isn't an ISO time") from error
    try:
        inference = Inference(
            _ids(record.get("pairs")), tuple(_showing(showing) for showing in showings), at
        )
    except PreferenceFormatError:
        raise
    except ValueError as error:
        raise PreferenceFormatError(str(error)) from error
    if record.get("id") != inference.id:
        raise PreferenceFormatError(
            f"id {record.get('id')!r} doesn't match the record ({inference.id}): "
            "it isn't edited by hand"
        )
    return inference


def _showing(value: object) -> Showing:
    if not isinstance(value, dict) or set(value) != SHOWING_FIELDS:
        raise PreferenceFormatError("a showing has a title, a rule, its pairs and against")
    return Showing(value["title"], value["rule"], _ids(value["pairs"]), value["against"])


def _ids(value: object) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(key, str) for key in value):
        raise PreferenceFormatError("pairs must be a list of ids")
    return tuple(value)


def _content(inference: Inference) -> dict[str, Any]:
    return {
        "pairs": list(inference.pairs),
        "showings": [
            {
                "title": showing.title,
                "rule": showing.rule,
                "pairs": list(showing.pairs),
                "against": showing.against,
            }
            for showing in inference.showings
        ],
    }


def _prompt(batch: Sequence[Pair], known: Sequence[tuple[str, str]]) -> str:
    edits = "\n\n".join(
        f"Edit {number}\n"
        + tagged("before", pair.before or "(nothing: the paragraph was added)")
        + "\n"
        + tagged("after", pair.after or "(nothing: the paragraph was cut)")
        for number, pair in enumerate(batch, start=1)
    )
    recorded = "\n".join(
        f"P{number}. {title}: {rule}" for number, (title, rule) in enumerate(known, start=1)
    )
    on_record = f"\nThe preferences on record:\n\n{tagged('recorded', recorded)}\n" if known else ""
    return INFER.format(edits=tagged("edits", edits), known=on_record)


def _showings(
    text: str, batch: Sequence[Pair], known: Sequence[tuple[str, str]], ruled: set[str]
) -> tuple[Showing, ...]:
    """The preferences the model answered, checked; a ValueError says what's wrong with them.

    One with the title of a rule is the rule's, and dropped. One named twice is one showing.
    """
    entries = json_object(text).get("preferences")
    if not isinstance(entries, list):
        raise ValueError("preferences must be a list")
    titles = {title.casefold(): (title, rule) for title, rule in known}
    found: dict[tuple[str, bool], tuple[str, str, set[int]]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("each preference must be an object")
        against = entry.get("against", False)
        if type(against) is not bool:
            raise ValueError("against must be true or false")
        edits = _edits(entry.get("edits"), len(batch))
        recorded = entry.get("recorded")
        if recorded is not None:
            title, rule = _recorded(recorded, known)
        else:
            title = bare_title(_line(entry, "title"))
            rule = _line(entry, "rule")
            if not title:
                raise ValueError("title must be text")
            if title.casefold() in ruled:
                continue
            if title.casefold() not in titles and against:
                raise ValueError("a new preference can't be one the edits go against")
            title, rule = titles.setdefault(title.casefold(), (title, rule))
        found.setdefault((title.casefold(), against), (title, rule, set()))[2].update(edits)
    return tuple(
        Showing(title, rule, tuple(batch[number - 1].id for number in sorted(edits)), against)
        for (_, against), (title, rule, edits) in found.items()
    )


def _recorded(label: object, known: Sequence[tuple[str, str]]) -> tuple[str, str]:
    """The preference on record a label names: its title and its statement."""
    named = LABEL.fullmatch(label) if isinstance(label, str) else None
    if named is None or int(named[1]) > len(known):
        raise ValueError(f"no preference {label!r} is on record")
    return known[int(named[1]) - 1]


def _edits(value: object, count: int) -> set[int]:
    if not isinstance(value, list) or not value:
        raise ValueError("edits must list the edits that show the preference")
    for number in value:
        if type(number) is not int or not 1 <= number <= count:
            raise ValueError(f"there's no edit {number!r}")
    return set(value)


def _line(entry: dict[str, Any], name: str) -> str:
    """A value that's text, on one line: it goes into the rules file as it is."""
    value = entry.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be text")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ValueError(f"{name} isn't valid Unicode text") from error
    return " ".join(value.split())
