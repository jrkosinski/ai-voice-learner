"""Learning: a person's edits recorded as pairs in the voice's full record, and what reasons say.

Two ways in. A file the system drafted or rewrote has a baseline beside it; `learn_from_file` splits
the change from the baseline to the file as it stands into hunks and records each as a pair. It then
moves the baseline on to the text it read, written beside the file without touching it: the next
learn records only what changed since. Edits made anywhere else come as two texts to
`learn_from_texts`, which records their hunks the same way.

A pair holds one paragraph before and after; a paragraph cut has nothing after, and one added has
nothing before. A pair from a file says whether its before was the model's text or the person's
own, from an earlier learn. The record keeps every pair once, however often it's seen.

A reason, when the person gives one, goes with every pair of the learn, and is read first
(`voice_learner.core.reasons`). A one-off's pairs are recorded and kept from the learner. A rule
the reason states is added to the voice's rules; one the voice has already is named. An unclear
reason files a question, and its pairs wait for the answer; pairs with an open question already
aren't asked about again. The model's reading goes in each pair's context. Without a reason, an
edit whose after breaks a rule its before kept files a question too.

The rules are saved first, the questions next, and the pairs last: pairs are never in the record
without the questions they wait on. A reason that can't be read, or a rule or a question that
can't be saved, records nothing, and the learn can be tried again. Until the pairs are recorded,
the voice is read only when a reason's words are read or the edits are checked against its rules.
A voice that can't be read stops a learn whose reason needs it; otherwise the pairs are recorded
unchecked, and the learn says why. Counting the evidence afterwards reads it again.

`answer_question` takes the person's answer to a question as a reason, read the same way, and
`learnable` gives the pairs the learner learns from: every pair but the one-offs and those waiting
on an answer.

After a learn that records pairs, and after an answer, the evidence for each rule code can check is
counted again from those pairs and the person's samples (`voice_learner.core.evidence`) and saved
with the rules when it changed. The words the person swaps and cuts are counted with it, and a learn
reports the phrases taken out often enough to ban (`voice_learner.core.swaps`). Counting that fails
leaves the learn done, and says why; the next learn counts again. `recount` does the same on its
own.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime

from voice_learner.core.baselines import BaselineFormatError
from voice_learner.core.documents import Document, Evidence, RuleData, VoiceFormatError
from voice_learner.core.evidence import count, with_counts
from voice_learner.core.hunks import hunks
from voice_learner.core.pairs import Channel, Context, Pair, Reason
from voice_learner.core.questions import Answer, Question, broken_rules
from voice_learner.core.reasons import (
    ONE_OFF_TAGS,
    READ_AS,
    Read,
    Reading,
    ReadingError,
    read_reason,
    unread,
)
from voice_learner.core.swaps import Candidate, candidates
from voice_learner.core.voice import Voice
from voice_learner.core.writing import WritingError
from voice_learner.ports.model import Model, Usage
from voice_learner.ports.voices import VoiceStore
from voice_learner.ports.workspace import Workspace

# The question an edit that breaks a rule files.
BROKEN = (
    'The edit wrote "{found}", which the rule "{rule}" bans. Was that this once, or is the rule '
    "wrong?"
)


class LearningError(Exception):
    """A learn that was refused or failed, and why; the message says if pairs were recorded.

    `usage` is what the model had used when it failed: nothing, unless a reason was being read.
    """

    def __init__(self, message: str, *, usage: Usage | None = None) -> None:
        """Keep what the model used."""
        super().__init__(message)
        self.usage = usage if usage is not None else Usage()


@dataclass(frozen=True, slots=True)
class Learned:
    """What a learn found and did.

    The pairs it found, and how many of them the record didn't hold already. `read_as` is how the
    reason was taken, None with no reason. `rule` names a rule the reason stated, and `rule_added`
    says whether it was new to the voice. `questions` are the ones the pairs wait on. `unchecked`
    says why the edits weren't checked against the rules, when they couldn't be, and `uncounted`
    why the evidence wasn't counted again. `candidates` are the phrases the person has taken out of
    drafts often enough that the voice could ban them. `usage` is what reading the reason used.
    """

    pairs: tuple[Pair, ...]
    added: int
    read_as: Reading | None = None
    rule: str | None = None
    rule_added: bool = False
    questions: tuple[Question, ...] = ()
    unchecked: str | None = None
    uncounted: str | None = None
    candidates: tuple[Candidate, ...] = ()
    usage: Usage = field(default_factory=Usage)


@dataclass(frozen=True, slots=True)
class Answered:
    """An answer as kept, the rule it stated or went against, if one, and what reading used.

    `uncounted` says why the evidence wasn't counted again after it, when it couldn't be, and
    `candidates` are the phrases taken out often enough to ban, counting the pairs it let in.
    """

    answer: Answer
    rule: str | None = None
    rule_added: bool = False
    uncounted: str | None = None
    candidates: tuple[Candidate, ...] = ()
    usage: Usage = field(default_factory=Usage)


def learn_from_file(
    document: str,
    *,
    workspace: Workspace,
    store: VoiceStore,
    now: datetime,
    reason: Reason | None = None,
    model: Model | None = None,
) -> Learned:
    """Record the person's edits to a document since its baseline, then move the baseline on."""
    _check_time(now)
    document = _normal(document)
    try:
        workspace.check(document)
        baseline = workspace.baseline(document)
        if baseline is None:
            raise LearningError(
                f"{document} has no baseline: the system didn't write it, and there's nothing to "
                "learn from"
            )
        current = workspace.read(document)
    except (WritingError, BaselineFormatError) as error:
        raise LearningError(str(error)) from error
    context = {
        "document": document,
        "kind": baseline.kind.value,
        "voice": baseline.voice,
        "model": baseline.model,
        "before_by": "model" if baseline.learned_at is None else "person",
    }
    learned = _record(baseline.text, current, Channel.FILE_EDIT, store, now, context, reason, model)
    if current != baseline.text:
        try:
            workspace.keep_baseline(document, replace(baseline, text=current, learned_at=now))
        except OSError as error:
            message = f"the pairs are recorded; the baseline couldn't be moved on: {error.strerror}"
            raise LearningError(message, usage=learned.usage) from error
    return learned


def learn_from_texts(
    before: str,
    after: str,
    *,
    store: VoiceStore,
    now: datetime,
    context: Mapping[str, str] | None = None,
    reason: Reason | None = None,
    model: Model | None = None,
) -> Learned:
    """Record the edits from one text to another, made anywhere."""
    _check_time(now)
    return _record(before, after, Channel.BEFORE_AFTER, store, now, context or {}, reason, model)


def answer_question(
    question: str,
    reason: Reason,
    *,
    store: VoiceStore,
    now: datetime,
    model: Model | None = None,
) -> Answered:
    """Keep the person's answer to an open question, read as a learn's reason is."""
    _check_time(now)
    entries = _entries(store)
    asked = next((e for e in entries if isinstance(e, Question) and e.id == question), None)
    if asked is None:
        raise LearningError(f"there's no question {question!r}")
    if any(isinstance(e, Answer) and e.question == question for e in entries):
        raise LearningError(f"question {question!r} is answered already")
    read = unread(reason)
    if _needs_reading(reason, model):
        voice = _load(store)
        pairs = {pair.id: pair for pair in _pairs(store)}
        edits = [(pairs[key].before, pairs[key].after) for key in asked.pairs if key in pairs]
        read = _read(reason, edits, voice, model, now, asked=asked.text, broken=asked.rule)
    _save_rules(store, read)
    answer = Answer(question, reason, now, read.reading if read.by_model else None)
    try:
        store.questions.append([answer])
    except OSError as error:
        saved = f"the rule {read.rule!r} is saved; " if read.rules is not None else ""
        message = f"{saved}the answer can't be kept: {error.strerror}"
        raise LearningError(message, usage=read.usage) from error
    uncounted, offered = _counted(store)
    return Answered(answer, read.rule, read.added, uncounted, offered, read.usage)


@dataclass(frozen=True, slots=True)
class Counted:
    """The evidence as counted, the phrases the voice could ban, and why samples were left out.

    `candidates` are the phrases the person took out of drafts, net of putting them back, at least
    the voice's `graduate_after` times (`voice_learner.core.swaps`).
    """

    counts: dict[str, Evidence]
    candidates: tuple[Candidate, ...] = ()
    skipped: str | None = None


def recount(store: VoiceStore) -> Counted:
    """Count the evidence for each rule code can check, and save it with the rules if it changed.

    Samples that can't be read are left out, and the edits counted without them. The word swaps
    and cuts are counted too, and come back as candidates; nothing is written for them.
    """
    counted, rules = _tally(store)
    if rules is not None:
        _save_counts(store, rules)
    return counted


def _tally(store: VoiceStore) -> tuple[Counted, Document[RuleData] | None]:
    """Count everything, and the rules with the counts in them when those changed."""
    try:
        voice = store.load()
        entries = store.questions.read()
        recorded = store.pairs.read()
    except (ValueError, OSError) as error:
        raise LearningError(f"the evidence can't be counted: {_cause(error)}") from error
    skipped = None
    try:
        samples = store.samples()
    except (ValueError, OSError) as error:
        samples = []
        skipped = f"the samples can't be read, and only the edits are counted: {_cause(error)}"
    pairs = learnable(recorded, entries)
    counts = count(voice, pairs, samples, decided=_decided(recorded, entries))
    rules = with_counts(voice.rules, counts)
    found = candidates(voice, pairs, threshold=voice.settings.graduate_after)
    changed = rules if rules is not voice.rules else None
    return Counted(counts, tuple(found), skipped), changed


def _save_counts(store: VoiceStore, rules: Document[RuleData]) -> None:
    try:
        store.save_rules(rules)
    except (ValueError, OSError) as error:
        raise LearningError(f"the evidence can't be saved: {_cause(error)}") from error


def _decided(
    recorded: list[Pair], entries: list[Question | Answer]
) -> dict[tuple[str, str, str], bool]:
    """What each answered question about a broken rule said: whether it went against the rule."""
    pairs = {pair.id: pair for pair in recorded}
    answers: dict[str, Answer] = {}
    for entry in entries:
        if isinstance(entry, Answer):
            answers.setdefault(entry.question, entry)
    decided: dict[tuple[str, str, str], bool] = {}
    for entry in entries:
        if isinstance(entry, Question) and entry.rule is not None and entry.id in answers:
            against = answers[entry.id].read_as == Reading.AGAINST
            for key in entry.pairs:
                if key in pairs:
                    decided[(pairs[key].before, pairs[key].after, entry.rule)] = against
    return decided


def _counted(store: VoiceStore) -> tuple[str | None, tuple[Candidate, ...]]:
    """Count again: why not, or why samples were left out, when either happened; the candidates.

    Counts that can't be saved leave the candidates counted.
    """
    try:
        counted, rules = _tally(store)
    except LearningError as error:
        return str(error), ()
    if rules is not None:
        try:
            _save_counts(store, rules)
        except LearningError as error:
            return str(error), counted.candidates
    return counted.skipped, counted.candidates


def _cause(error: ValueError | OSError) -> str:
    """What went wrong, naming the file when it was a file."""
    if isinstance(error, OSError) and error.strerror:
        return f"{error.filename}: {error.strerror}" if error.filename else error.strerror
    return str(error)


def learnable(pairs: Iterable[Pair], entries: Iterable[Question | Answer]) -> list[Pair]:
    """The pairs the learner learns from: all but the one-offs and those waiting on an answer."""
    questions: dict[str, list[Question]] = {}
    answers: dict[str, Answer] = {}
    for entry in entries:
        if isinstance(entry, Question):
            for key in entry.pairs:
                questions.setdefault(key, []).append(entry)
        else:
            answers.setdefault(entry.question, entry)
    kept: list[Pair] = []
    for pair in pairs:
        if _one_off(pair.reason, pair.context.get(READ_AS)):
            continue
        asked = questions.get(pair.id, [])
        if any(question.id not in answers for question in asked):
            continue
        said = [answers[question.id] for question in asked]
        if any(_one_off(answer.reason, answer.read_as) for answer in said):
            continue
        kept.append(pair)
    return kept


def _one_off(reason: Reason | None, read_as: str | None) -> bool:
    tagged = reason is not None and bool(reason.tags & ONE_OFF_TAGS)
    return tagged or read_as == Reading.ONE_OFF


def _record(
    before: str,
    after: str,
    channel: Channel,
    store: VoiceStore,
    now: datetime,
    context: Mapping[str, str],
    reason: Reason | None,
    model: Model | None,
) -> Learned:
    found = hunks(before, after)
    if not found:
        return Learned(pairs=(), added=0)
    voice, unchecked = None, None
    if reason is None or _needs_reading(reason, model):
        try:
            voice = store.load()
        except VoiceFormatError as error:
            if reason is not None:
                raise LearningError(
                    f"the voice can't be read, and the reason needs it: {error}; nothing was "
                    "recorded"
                ) from error
            unchecked = f"the voice can't be read: {error}"
    read = None
    if reason is not None:
        edits = [(hunk.before, hunk.after) for hunk in found]
        read = _read(reason, edits, voice, model, now) if voice is not None else unread(reason)
        if read.by_model:
            context = {**context, READ_AS: read.reading.value}
    pairs = tuple(Pair(h.before, h.after, channel, now, Context(context), reason) for h in found)
    usage = read.usage if read is not None else Usage()
    questions: list[Question] = []
    if read is not None and read.question is not None:
        questions.append(_unclear(store, read.question, pairs, now, usage))
    if reason is None and voice is not None:
        questions += _broken(voice, pairs, now)
    _save_rules(store, read)
    if questions:
        try:
            store.questions.append(questions)
        except OSError as error:
            message = f"the questions can't be kept: {error.strerror}; nothing was recorded"
            raise LearningError(message, usage=usage) from error
    try:
        added = store.pairs.append(pairs)
    except OSError as error:
        saved = f"the rule {read.rule!r} is saved; " if read and read.rules is not None else ""
        message = f"{saved}the pairs can't be recorded: {error.strerror}"
        raise LearningError(message, usage=usage) from error
    uncounted, offered = _counted(store)
    return Learned(
        pairs=pairs,
        added=added,
        read_as=read.reading if read is not None else None,
        rule=read.rule if read is not None else None,
        rule_added=read is not None and read.added,
        questions=tuple(questions),
        unchecked=unchecked,
        uncounted=uncounted,
        candidates=offered,
        usage=usage,
    )


def _needs_reading(reason: Reason, model: Model | None) -> bool:
    """Whether a reason's words go to the model: there are words, a model, and no one-off tag."""
    return reason.text is not None and model is not None and not reason.tags & ONE_OFF_TAGS


def _unclear(
    store: VoiceStore, text: str, pairs: tuple[Pair, ...], now: datetime, usage: Usage
) -> Question:
    """The question an unclear reason asks, or the open one the same pairs wait on already."""
    ids = tuple(pair.id for pair in pairs)
    try:
        entries = store.questions.read()
    except (ValueError, OSError) as error:
        message = f"the questions can't be read: {error}; nothing was recorded"
        raise LearningError(message, usage=usage) from error
    answered = {entry.question for entry in entries if isinstance(entry, Answer)}
    for entry in entries:
        if isinstance(entry, Question) and entry.pairs == ids and entry.id not in answered:
            return entry
    return Question(text, ids, now)


def _read(
    reason: Reason,
    edits: list[tuple[str, str]],
    voice: Voice,
    model: Model | None,
    now: datetime,
    *,
    asked: str | None = None,
    broken: str | None = None,
) -> Read:
    try:
        return read_reason(
            reason, edits, voice=voice, model=model, now=now, asked=asked, broken=broken
        )
    except ReadingError as error:
        raise LearningError(f"{error}; nothing was recorded", usage=error.usage) from error


def _save_rules(store: VoiceStore, read: Read | None) -> None:
    """Save the rules as a reason changed them, before anything is recorded."""
    if read is None or read.rules is None:
        return
    try:
        store.save_rules(read.rules)
    except (VoiceFormatError, OSError) as error:
        cause = error.strerror if isinstance(error, OSError) else str(error)
        raise LearningError(
            f"the rule {read.rule!r} couldn't be saved: {cause}; nothing was recorded",
            usage=read.usage,
        ) from error


def _broken(voice: Voice, pairs: tuple[Pair, ...], now: datetime) -> list[Question]:
    """A question for each rule a pair's after breaks that its before kept."""
    questions: list[Question] = []
    for pair in pairs:
        asked: set[str] = set()
        for finding in broken_rules(voice, pair.before, pair.after):
            if finding.rule not in asked:
                asked.add(finding.rule)
                text = BROKEN.format(found=finding.found, rule=finding.rule)
                questions.append(Question(text, (pair.id,), now, rule=finding.rule))
    return questions


def _load(store: VoiceStore) -> Voice:
    try:
        return store.load()
    except VoiceFormatError as error:
        raise LearningError(f"the voice can't be read: {error}") from error


def _entries(store: VoiceStore) -> list[Question | Answer]:
    try:
        return store.questions.read()
    except (ValueError, OSError) as error:
        raise LearningError(f"the questions can't be read: {error}") from error


def _pairs(store: VoiceStore) -> list[Pair]:
    try:
        return store.pairs.read()
    except (ValueError, OSError) as error:
        raise LearningError(f"the pairs can't be read: {error}") from error


def _normal(document: str) -> str:
    """A document's path spelled one way: no `.`, no `..` that can be resolved, no doubled slash."""
    parts: list[str] = []
    for part in document.split("/"):
        if part in ("", "."):
            continue
        if part == ".." and parts and parts[-1] != "..":
            parts.pop()
        else:
            parts.append(part)
    return "/".join(parts) or "."


def _check_time(now: datetime) -> None:
    if now.utcoffset() is None:
        raise LearningError("the time needs a time zone")
