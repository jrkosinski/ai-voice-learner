"""Graduation: a candidate checked by the replay gate, written into the rules, and remembered.

A candidate (`voice_learner.core.swaps`) graduates into `WritingStyle.md` as a banned entry. A new
word goes into one rule at the end, `LEARNED`, made the first time it's needed, with what the person
wrote in its place as its alternatives. A word a rule bans already gains its new alternatives in its
own entry; a pattern takes none from here.

Before it graduates, the replay gate checks it. A sample of past edits whose before holds the word,
the most recent first, is rewritten in the voice; a rewrite that holds the word is then fixed for
it alone, as the cut pass would once the word is banned. Each rewrite and each fix is held against
what the person wrote, in words changed (`distance`). A fix changes the word alone, and the two
distances differ by what banning it does, whatever else the rewrite changed. The gate is a veto:
the candidate is blocked only when the fixed rewrites sit further from the person's text, on
average, by more than `VETO_MARGIN` words an edit. A gate that demanded proof would block good
rules on a few edits.

A preference edits with no reason have shown often enough (`voice_learner.core.preferences`)
graduates as a rule of its own at the end of the rules, prose under its title. Its gate replays the
edits that show it: each before is rewritten in the voice as it stands, then changed only where it
breaks the new rule, and the two are held against what the person wrote, as a word's are. What the
gate compares is again the rule alone. The model is asked first whether the new rule can be followed
along with the voice's own: one that contradicts a rule is vetoed, and the record names the rule.

Every graduation and veto is kept in the voice's record of them, and so is a graduate the person
has since taken out of the rules, when it's noticed. A word vetoed or taken out is held back until
it's been taken out in as many more learns as the threshold: the person's removal is a veto that
more evidence can overturn. A preference is held back the same way, until as many more learns show
it. Its rule was taken out when neither its title nor its statement is in the rules any longer.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from voice_learner.core.checks import Finding, check
from voice_learner.core.documents import Banned, Document, RuleData
from voice_learner.core.pairs import ID_LENGTH, Pair
from voice_learner.core.preferences import Preference, is_ruled
from voice_learner.core.reasons import bare_title, json_object
from voice_learner.core.swaps import Candidate, bare_words, holds
from voice_learner.core.voice import Voice
from voice_learner.core.writing import is_cut, rewrite_prompt, system_prompt, tagged
from voice_learner.ports.model import Model, ModelError, Usage

LEARNED = "Learned Word Choices"
LEARNED_TEXT = (
    "Words taken out of drafts again and again, learned from the edits: each is banned, with what "
    "was written in its place."
)
# How many words an edit further from the person's text the fixed rewrites may sit, on average,
# before the gate vetoes.
VETO_MARGIN = 0.5
FORMAT_VERSION = 1
FIELDS = frozenset(
    {
        "v",
        "id",
        "outcome",
        "phrase",
        "alternatives",
        "rule",
        "taken_out",
        "at",
        "distances",
        "preference",
        "conflict",
    }
)

FIX = """\
Below is a text, and what plain code found in it that the voice bans. Change only what was \
found: put what the voice says instead, or cut it. Leave every other word as it is.

{found}

{text}

Reply with the text alone: no preamble, no notes on it, no code fence around it."""

KEEP = """\
Below are a rule for the writing and a text. Change only what breaks the rule, the way the rule \
says. Leave every other word as it is, and a text that keeps the rule already unchanged.

{rule}

{text}

Reply with the text alone: no preamble, no notes on it, no code fence around it."""


CONFLICT = """\
Below is a new rule that could join the voice's rules above. Say whether it contradicts one of \
them: whether a writer who keeps that rule would have to break the new one, in the same sentence. \
A new rule that adds to a rule above, narrows it or repeats it doesn't contradict it.

{rule}

Answer with one JSON object, alone: {{"contradicts": ...}}, the title of the rule it contradicts, \
or null when there's none."""


class GraduationFormatError(ValueError):
    """A line that can't be read as a graduation, and why."""


class Outcome(StrEnum):
    """What became of a candidate, or of a graduate."""

    GRADUATED = "graduated"
    VETOED = "vetoed"
    REMOVED = "removed"


@dataclass(frozen=True, slots=True)
class Graduation:
    """A candidate graduated or vetoed, or a graduate the person took out, and when.

    `rule` is the rule it went into; `taken_out` how many learns had taken it out then; and
    `distances` the gate's mean distances, with the rule and without, when the gate ran. With
    `preference`, `phrase` is the preference's title, and `taken_out` how many learns had shown it;
    `conflict` is the title of the rule it was vetoed for contradicting.
    """

    outcome: Outcome
    phrase: str
    alternatives: tuple[str, ...]
    rule: str | None
    taken_out: int
    at: datetime
    distances: tuple[float, float] | None = None
    preference: bool = False
    conflict: str | None = None

    def __post_init__(self) -> None:
        """Refuse a record that couldn't be read back, and keep the time in UTC."""
        if not isinstance(self.phrase, str) or not self.phrase.strip():
            raise ValueError("a graduation needs its phrase")
        if not all(isinstance(alternative, str) for alternative in self.alternatives):
            raise ValueError("alternatives must be text")
        if type(self.taken_out) is not int or self.taken_out < 0:
            raise ValueError("taken_out must be a whole number, zero or more")
        if not isinstance(self.at, datetime) or self.at.utcoffset() is None:
            raise ValueError("at needs a time zone")
        object.__setattr__(self, "at", self.at.astimezone(UTC))

    @property
    def id(self) -> str:
        """The record's id: everything it says."""
        canonical = json.dumps(_content(self), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode()).hexdigest()[:ID_LENGTH]


@dataclass(frozen=True, slots=True)
class Gated:
    """What the replay gate found: whether it vetoes, the mean distances, and the edits it used.

    `conflict` is the rule a preference contradicts, which vetoes it with nothing replayed.
    """

    vetoed: bool
    with_rule: float
    without: float
    edits: int
    usage: Usage = field(default_factory=Usage)
    conflict: str | None = None

    @property
    def distances(self) -> tuple[float, float] | None:
        """The mean distances with the rule and without, or None when nothing was replayed."""
        return (self.with_rule, self.without) if self.edits else None


def distance(first: str, second: str) -> int:
    """How many words it takes to turn one text into the other, in any case, without punctuation."""
    old, new = bare_words(first), bare_words(second)
    row = list(range(len(new) + 1))
    for i, word in enumerate(old, start=1):
        previous, row[0] = row[0], i
        for j, other in enumerate(new, start=1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (word != other))
    return row[-1]


def with_graduated(voice: Voice, candidate: Candidate) -> tuple[Document[RuleData], str]:
    """The voice's rules with the candidate in them, and the title of the rule it went into.

    Refused, with a ValueError: a new word the rules ban already; a word banned by a pattern, which
    takes no alternatives; a word banned by a pinned rule, whose bans are the person's to change;
    and a phrase `check` wouldn't find as the person wrote it, punctuation inside it. A new word
    goes into Learned Word Choices pinned or not: what the person wrote there stays as it is.
    """
    rules = voice.rules
    alternatives = tuple(alternative for alternative, _ in candidate.swapped_for)
    if candidate.rule is not None:
        data = rules.section(candidate.rule).data
        if data.pinned:
            raise ValueError(f"{candidate.rule!r} is pinned: its bans are the person's to change")
        for index, entry in enumerate(data.banned):
            if any(_matches(word, candidate.phrase) for word in entry.words):
                grown = replace(entry, alternatives=entry.alternatives + alternatives)
                banned = (*data.banned[:index], grown, *data.banned[index + 1 :])
                return rules.with_data(candidate.rule, replace(data, banned=banned)), candidate.rule
        raise ValueError(
            f"{candidate.phrase!r} is banned by a pattern, which takes no alternatives"
        )
    if _banned_by(rules, candidate.phrase) is not None:
        raise ValueError(f"{candidate.phrase!r} is banned already")
    entry = Banned(words=(candidate.phrase,), alternatives=alternatives)
    if any(section.title == LEARNED for section in rules.sections):
        data = rules.section(LEARNED).data
        grown_rules = rules.with_data(LEARNED, replace(data, banned=(*data.banned, entry)))
    else:
        grown_rules = rules.with_section(LEARNED, LEARNED_TEXT, RuleData(banned=(entry,)))
    written = candidate.written or candidate.phrase
    words = tuple(candidate.phrase.split())
    if not any(
        bare_words(f.found) == words for f in check(replace(voice, rules=grown_rules), written)
    ):
        raise ValueError(
            f"{written!r} wouldn't be found as written: its words have punctuation between"
        )
    return grown_rules, LEARNED


def gate(
    candidate: Candidate,
    *,
    voice: Voice,
    rules: Document[RuleData],
    pairs: Iterable[Pair],
    model: Model,
    replays: int,
) -> Gated:
    """Rewrite past edits with the candidate banned and without it; veto if it takes them away.

    `rules` are the voice's rules with the candidate in them. A model that fails raises its error.
    """
    words = tuple(candidate.phrase.split())
    sample: list[Pair] = []
    seen: set[tuple[str, str]] = set()
    for pair in sorted(pairs, key=lambda pair: pair.recorded_at, reverse=True):
        key = (pair.before, pair.after)
        if pair.before and pair.after and key not in seen and holds(bare_words(pair.before), words):
            seen.add(key)
            sample.append(pair)
    sample = sample[:replays]
    banning = replace(voice, rules=rules)
    system = system_prompt(voice)
    usage = Usage()
    with_rule: list[int] = []
    without: list[int] = []
    try:
        for pair in sample:
            rewritten = model.complete(system=system, prompt=rewrite_prompt(pair.before))
            usage += rewritten.usage
            text = rewritten.text.strip()
            fixed, usage = _fix(text, words, banning, model, system, usage)
            plain = text
            if candidate.rule is not None:
                plain, usage = _fix(text, words, voice, model, system, usage)
            with_rule.append(distance(fixed, pair.after))
            without.append(distance(plain, pair.after))
    except ModelError as error:
        error.usage = usage + error.usage
        raise
    return _gated(with_rule, without, usage)


def with_preference(
    voice: Voice, preference: Preference, now: datetime
) -> tuple[Document[RuleData], str]:
    """The voice's rules with the preference at the end as a rule, and the rule's title.

    Refused, with a ValueError: a title a rule has already, and rules that end inside a code block
    left open.
    """
    title = preference.title
    if is_ruled(voice.rules, title, preference.rule):
        raise ValueError(f"the voice has the rule {title!r} already")
    if not voice.rules.takes_sections():
        raise ValueError("WritingStyle.md ends inside a code block left open")
    body = f"{preference.rule}\n\nLearned {now.date().isoformat()}, from edits given no reason."
    return voice.rules.with_section(title, body, RuleData()), title


def gate_preference(
    preference: Preference,
    *,
    voice: Voice,
    pairs: Iterable[Pair],
    model: Model,
    replays: int,
) -> Gated:
    """Rewrite the edits that show the preference, then hold each to it; veto if that hurts.

    `voice` is the voice without the preference. One that contradicts a rule of it is vetoed first,
    with nothing replayed. Only edits with text on both sides are replayed, the most recent first. A
    model that fails raises its error.
    """
    showing = set(preference.pairs)
    sample = [pair for pair in pairs if pair.id in showing and pair.before and pair.after]
    sample = sorted(sample, key=lambda pair: pair.recorded_at, reverse=True)[:replays]
    system = system_prompt(voice)
    rule = tagged("rule", f"{preference.title}: {preference.rule}")
    conflict, usage = _conflict(voice, rule, model)
    if conflict is not None:
        return Gated(True, 0.0, 0.0, 0, usage, conflict)
    with_rule: list[int] = []
    without: list[int] = []
    try:
        for pair in sample:
            rewritten = model.complete(system=system, prompt=rewrite_prompt(pair.before))
            usage += rewritten.usage
            text = rewritten.text.strip()
            kept = model.complete(
                system=system, prompt=KEEP.format(rule=rule, text=tagged("text", text))
            )
            usage += kept.usage
            with_rule.append(distance(kept.text.strip() or text, pair.after))
            without.append(distance(text, pair.after))
    except ModelError as error:
        error.usage = usage + error.usage
        raise
    return _gated(with_rule, without, usage)


def _conflict(voice: Voice, rule: str, model: Model) -> tuple[str | None, Usage]:
    """The title of the voice's rule the new one contradicts, if any, and what asking used.

    An answer that can't be used is a model that failed.
    """
    titles = {section.title.casefold(): section.title for section in voice.rules.sections}
    if not titles:
        return None, Usage()
    answer = model.complete(system=system_prompt(voice), prompt=CONFLICT.format(rule=rule))
    try:
        said = json_object(answer.text)["contradicts"]
        if said is None:
            return None, answer.usage
        return titles[bare_title(said).casefold()], answer.usage
    except (ValueError, KeyError, TypeError) as error:
        message = "its answer on whether the rule contradicts another can't be used"
        raise ModelError(message, usage=answer.usage) from error


def _gated(with_rule: list[int], without: list[int], usage: Usage) -> Gated:
    """What the distances say: a veto when the rule takes the edits further from the person."""
    if not with_rule:
        return Gated(vetoed=False, with_rule=0.0, without=0.0, edits=0, usage=usage)
    mean_with, mean_without = _mean(with_rule), _mean(without)
    vetoed = mean_with - mean_without > VETO_MARGIN
    return Gated(vetoed, mean_with, mean_without, len(with_rule), usage)


def _fix(
    text: str, words: tuple[str, ...], voice: Voice, model: Model, system: str, usage: Usage
) -> tuple[str, Usage]:
    """The text fixed for the phrase as the voice bans it, as the cut pass would; and the usage.

    A text without the phrase needs no fix, and a fix that isn't a cut of the text is thrown away,
    as the cut pass throws it away.
    """
    found = [finding for finding in check(voice, text) if bare_words(finding.found) == words]
    if not found:
        return text, usage
    prompt = FIX.format(found=_found(found), text=tagged("text", text))
    completion = model.complete(system=system, prompt=prompt)
    fixed = completion.text.strip()
    return (fixed if is_cut(text, fixed) else text), usage + completion.usage


def review(
    candidates: Sequence[Candidate],
    records: Sequence[Graduation],
    rules: Document[RuleData],
    *,
    counts: Mapping[str, int],
    threshold: int,
    now: datetime,
) -> tuple[list[Candidate], list[Graduation]]:
    """The candidates not held back, and a record of each graduate the person has taken out.

    A word's latest record decides. A graduate no longer in the rules was taken out: that's
    recorded, with how many learns had taken the word out by then (`counts`, every phrase's). A
    word vetoed or taken out is held back until it's been taken out in `threshold` more learns. A
    graduate still in the rules holds back a candidate for it, unless the candidate brings new
    alternatives to a rule.
    """
    latest = {graduate.phrase: graduate for graduate in records if not graduate.preference}
    removed: list[Graduation] = []
    for phrase, graduate in latest.items():
        if graduate.outcome is Outcome.GRADUATED and not _present(rules, graduate):
            taken_out = counts.get(phrase, graduate.taken_out)
            gone = Graduation(
                Outcome.REMOVED, phrase, graduate.alternatives, graduate.rule, taken_out, now
            )
            removed.append(gone)
            latest[phrase] = gone
    eligible = [
        candidate
        for candidate in candidates
        if (held := latest.get(candidate.phrase)) is None
        or (held.outcome is Outcome.GRADUATED and candidate.rule is not None)
        or (
            held.outcome is not Outcome.GRADUATED
            and candidate.taken_out >= held.taken_out + threshold
        )
    ]
    return eligible, removed


def review_preferences(
    preferences: Sequence[Preference],
    records: Sequence[Graduation],
    rules: Document[RuleData],
    *,
    threshold: int,
    now: datetime,
) -> tuple[list[Preference], list[Graduation]]:
    """The preferences ready to graduate, and a record of each one's rule the person took out.

    Ready is shown in `threshold` more learns than went against it, and not among the rules, by its
    title or its statement. One vetoed or taken out is held back until `threshold` more learns show
    it.
    """
    latest = {graduate.phrase.casefold(): graduate for graduate in records if graduate.preference}
    counted = {preference.title.casefold(): preference for preference in preferences}
    removed: list[Graduation] = []
    for name, graduate in latest.items():
        one = counted.get(name)
        if graduate.outcome is Outcome.GRADUATED and not is_ruled(
            rules, graduate.phrase, one.rule if one is not None else None
        ):
            gone = replace(
                graduate,
                outcome=Outcome.REMOVED,
                taken_out=one.shown if one is not None else graduate.taken_out,
                at=now,
                distances=None,
            )
            removed.append(gone)
            latest[name] = gone
    ready = [
        preference
        for preference in preferences
        if preference.net >= threshold
        and not is_ruled(rules, preference.title, preference.rule)
        and (
            (held := latest.get(preference.title.casefold())) is None
            or preference.shown >= held.taken_out + threshold
        )
    ]
    return ready, removed


def graduation_to_line(graduate: Graduation) -> str:
    """Write a graduation as one line of graduations.jsonl, with no newline at the end."""
    return json.dumps(
        {"v": FORMAT_VERSION, "id": graduate.id, **_content(graduate)}, ensure_ascii=False
    )


def graduation_from_line(line: str) -> Graduation:
    """Read one line of graduations.jsonl, refusing anything that isn't a graduation as written."""
    try:
        record = json.loads(line)
    except (ValueError, RecursionError) as error:
        raise GraduationFormatError("not valid JSON") from error
    if not isinstance(record, dict):
        raise GraduationFormatError("a graduation is a JSON object")
    version = record.get("v")
    if type(version) is not int or version != FORMAT_VERSION:
        raise GraduationFormatError(f"format version {version!r} isn't one this reads")
    unknown = sorted(set(record) - FIELDS)
    if unknown:
        raise GraduationFormatError(f"unknown field {unknown[0]!r}")
    try:
        graduate = _graduation(record)
    except GraduationFormatError:
        raise
    except ValueError as error:
        raise GraduationFormatError(str(error)) from error
    if record.get("id") != graduate.id:
        raise GraduationFormatError(
            f"id {record.get('id')!r} doesn't match the record ({graduate.id}): "
            "it isn't edited by hand"
        )
    return graduate


def _graduation(record: dict[str, Any]) -> Graduation:
    outcome = record.get("outcome")
    if outcome not in {item.value for item in Outcome}:
        raise GraduationFormatError(f"outcome {outcome!r} isn't one this reads")
    alternatives = record.get("alternatives", [])
    if not isinstance(alternatives, list):
        raise GraduationFormatError("alternatives must be a list of text")
    rule = record.get("rule")
    if rule is not None and not isinstance(rule, str):
        raise GraduationFormatError("rule must be a rule's title")
    phrase, at = record.get("phrase"), record.get("at")
    if not isinstance(phrase, str) or not isinstance(at, str):
        raise GraduationFormatError("a graduation needs its phrase and its time as text")
    try:
        when = datetime.fromisoformat(at)
    except ValueError as error:
        raise GraduationFormatError(f"at {at!r} isn't an ISO time") from error
    distances = record.get("distances")
    if distances is not None and (
        not isinstance(distances, list)
        or len(distances) != 2
        or not all(isinstance(d, int | float) and not isinstance(d, bool) for d in distances)
    ):
        raise GraduationFormatError("distances must be two numbers: with the rule and without")
    preference = record.get("preference", False)
    if type(preference) is not bool:
        raise GraduationFormatError("preference must be true or false")
    conflict = record.get("conflict")
    if conflict is not None and not isinstance(conflict, str):
        raise GraduationFormatError("conflict must be a rule's title")
    return Graduation(
        Outcome(outcome),
        phrase,
        tuple(alternatives),
        rule,
        record.get("taken_out"),  # type: ignore[arg-type]
        when,
        (float(distances[0]), float(distances[1])) if distances is not None else None,
        preference,
        conflict,
    )


def _content(graduate: Graduation) -> dict[str, Any]:
    content: dict[str, Any] = {
        "outcome": graduate.outcome.value,
        "phrase": graduate.phrase,
        "alternatives": list(graduate.alternatives),
        "rule": graduate.rule,
        "taken_out": graduate.taken_out,
        "at": graduate.at.isoformat(),
    }
    if graduate.distances is not None:
        content["distances"] = list(graduate.distances)
    if graduate.preference:
        content["preference"] = True
    if graduate.conflict is not None:
        content["conflict"] = graduate.conflict
    return content


def _present(rules: Document[RuleData], graduate: Graduation) -> bool:
    """Whether the rules still ban the phrase, and keep any of the alternatives it brought."""
    for section in rules.sections:
        for entry in section.data.banned:
            if any(_matches(word, graduate.phrase) for word in entry.words):
                kept = {" ".join(bare_words(alternative)) for alternative in entry.alternatives}
                if not graduate.alternatives or kept & set(graduate.alternatives):
                    return True
    return False


def _banned_by(rules: Document[RuleData], phrase: str) -> str | None:
    """The title of a rule that bans the phrase as one of its words, if one does."""
    for section in rules.sections:
        if any(_matches(word, phrase) for entry in section.data.banned for word in entry.words):
            return section.title
    return None


def _matches(word: str, phrase: str) -> bool:
    """Whether a banned word is the phrase, compared bare."""
    return " ".join(bare_words(word)) == phrase


def _found(found: list[Finding]) -> str:
    lines = "\n".join(
        f"- line {finding.line}: found {json.dumps(finding.found, ensure_ascii=False)}"
        + (f"; instead: {json.dumps(list(finding.alternatives))}" if finding.alternatives else "")
        for finding in found
    )
    return tagged("found", lines)


def _mean(values: list[int]) -> float:
    return sum(values) / len(values)
