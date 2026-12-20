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
edit whose after breaks a rule its before kept files a question too, unless the voice's
`ask_broken_rules` is off.

The rules are saved first, the questions next, and the pairs last: pairs are never in the record
without the questions they wait on. A reason that can't be read, or a rule or a question that can't
be saved, records none of the learn's edits, and the learn can be tried again. Until the pairs are
recorded, the voice is read only when a reason's words are read, or for a learn with no reason,
whose edits are checked against its rules when its settings say to. A voice that can't be read stops
a learn whose reason needs it; otherwise the pairs are recorded unchecked, and the learn says why.
Counting the evidence afterwards reads it again.

`answer_question` takes the person's answer to a question as a reason, read the same way, and
`learnable` gives the pairs the learner learns from: every pair but the one-offs and those waiting
on an answer.

After a learn that records pairs, and after an answer, the evidence for each rule is counted again
from those pairs and the person's samples (`voice_learner.core.evidence`) and saved with the rules
when it changed. Given a model, the recount first asks it about the edits and paragraphs it hasn't
judged against the rules code can't check, up to the voice's `judgments` setting, and keeps its
verdicts (`voice_learner.core.judging`); the rest wait for the next recount, and the learn says how
many. The words the person swaps and cuts are counted with it, and a learn reports the phrases taken
out often enough to ban (`voice_learner.core.swaps`), less those held back; a graduate the person
has taken out of the rules is recorded when it's noticed (`voice_learner.core.graduation`). Counting
that fails leaves the learn done, and says why; the next learn counts again. `recount` does the same
on its own.

An edit given no reason is read by the model for the preferences it shows, in the same recount, up
to the voice's `inferences` setting in calls, and what it says is kept
(`voice_learner.core.preferences`). An edit a question was asked about isn't: the answer is its
reason. A learn reports the preferences its reading found, and those shown in learns enough to
become rules.

`consolidate` graduates the candidates the replay gate lets through into the rules, phrases and
preferences alike, and records what became of each. With the voice's `graduation` automatic, it runs
after every learn.

The system saves the rules whole, and a save would take in whatever the person changed in them
since the system last saved: every save of the rules first records the person's edits to them as
pairs and pins the sections edited (`voice_learner.core.layers`). A count notices edits to the rules
and the essence even when no count changed, and saves them pinned. The learner doesn't learn from
those pairs. A copy of what was last saved that can't be read stops the save, and says why. A save
made for the person's edits alone fails no call: a read-only document is left alone, and any other
failure is said, as samples that can't be read are.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime

from voice_learner.core.baselines import BaselineFormatError
from voice_learner.core.documents import (
    Document,
    Evidence,
    ReadOnlyError,
    RuleData,
    VoiceFormatError,
)
from voice_learner.core.evidence import Sample, count, with_counts
from voice_learner.core.graduation import (
    Gated,
    Graduation,
    Outcome,
    gate,
    gate_preference,
    review,
    review_preferences,
    with_graduated,
    with_preference,
)
from voice_learner.core.hunks import hunks
from voice_learner.core.judging import judge, judged_rules, pending, valid
from voice_learner.core.layers import edited, notice_essence, notice_rules
from voice_learner.core.pairs import Channel, Context, Pair, Reason
from voice_learner.core.preferences import Preference, failures, infer, tally
from voice_learner.core.preferences import pending as unread_edits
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
from voice_learner.core.swaps import Candidate, candidates, taken_out
from voice_learner.core.voice import Voice
from voice_learner.core.writing import WritingError
from voice_learner.ports.model import Model, ModelError, Usage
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
    says why the edits weren't checked against the rules, when they couldn't be, and `uncounted` why
    the evidence wasn't counted again. `judged` is how many edits and paragraphs the model judged
    against the rules code can't check, and `waiting` how many still wait. `candidates` are the
    phrases the person has taken out of drafts often enough that the voice could ban them, and
    `removed` the graduates found taken out of the rules. `inferred` are the preferences the model
    found in edits given no reason, read now, with their counts; `preferences` those shown often
    enough to become rules; and `unread` how many edits still wait to be read. `pinned` names the
    rules the person edited since the system last saved them, pinned now, and `pinned_claims` the
    claims of the essence. With the voice's `graduation` automatic, `consolidated` is what the
    consolidation after the learn did, and `unconsolidated` why it couldn't run, when it failed.
    `usage` is what reading the reason, the judging, the inferring and the consolidation used.
    """

    pairs: tuple[Pair, ...]
    added: int
    read_as: Reading | None = None
    rule: str | None = None
    rule_added: bool = False
    questions: tuple[Question, ...] = ()
    unchecked: str | None = None
    uncounted: str | None = None
    judged: int = 0
    waiting: int = 0
    candidates: tuple[Candidate, ...] = ()
    removed: tuple[Graduation, ...] = ()
    pinned: tuple[str, ...] = ()
    pinned_claims: tuple[str, ...] = ()
    inferred: tuple[Preference, ...] = ()
    preferences: tuple[Preference, ...] = ()
    unread: int = 0
    consolidated: Consolidated | None = None
    unconsolidated: str | None = None
    usage: Usage = field(default_factory=Usage)


@dataclass(frozen=True, slots=True)
class Answered:
    """An answer as kept, the rule it stated or went against, if one, and what reading used.

    `uncounted` says why the evidence wasn't counted again after it, when it couldn't be; `judged`
    and `waiting` are the edits and paragraphs the model judged, and those still waiting;
    `candidates` are the phrases taken out often enough to ban, counting the pairs it let in,
    `removed` the graduates found taken out of the rules, and `pinned` and `pinned_claims` the
    rules and the claims the person edited, pinned now. `inferred`, `preferences` and `unread` are
    as a learn has them.
    """

    answer: Answer
    rule: str | None = None
    rule_added: bool = False
    uncounted: str | None = None
    judged: int = 0
    waiting: int = 0
    candidates: tuple[Candidate, ...] = ()
    removed: tuple[Graduation, ...] = ()
    pinned: tuple[str, ...] = ()
    pinned_claims: tuple[str, ...] = ()
    inferred: tuple[Preference, ...] = ()
    preferences: tuple[Preference, ...] = ()
    unread: int = 0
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
    pinned = _save_rules(store, read, now)
    answer = Answer(question, reason, now, read.reading if read.by_model else None)
    try:
        store.questions.append([answer])
    except OSError as error:
        saved = f"the rule {read.rule!r} is saved; " if read.rules is not None else ""
        message = f"{saved}the answer can't be kept: {error.strerror}"
        raise LearningError(message, usage=read.usage) from error
    counted = _counted(store, now, model)
    return Answered(
        answer,
        read.rule,
        read.added,
        counted.skipped,
        counted.judged,
        counted.waiting,
        counted.candidates,
        counted.removed,
        pinned + counted.pinned,
        counted.pinned_claims,
        counted.inferred,
        counted.preferences,
        counted.unread,
        read.usage + counted.usage,
    )


@dataclass(frozen=True, slots=True)
class Counted:
    """The evidence as counted, the phrases the voice could ban, and why samples were left out.

    `candidates` are the phrases the person took out of drafts, net of putting them back, at least
    the voice's `graduate_after` times (`voice_learner.core.swaps`). `judged` is how many edits and
    paragraphs the model judged this time, and `waiting` how many still wait for a verdict;
    `pinned` names the rules the person edited since the system last saved them, pinned now, and
    `pinned_claims` the claims of the essence. `inferred`, `preferences` and `unread` are as a learn
    has them. `usage` is what the judging and the inferring used.
    """

    counts: dict[str, Evidence]
    candidates: tuple[Candidate, ...] = ()
    removed: tuple[Graduation, ...] = ()
    pinned: tuple[str, ...] = ()
    pinned_claims: tuple[str, ...] = ()
    skipped: str | None = None
    judged: int = 0
    waiting: int = 0
    inferred: tuple[Preference, ...] = ()
    preferences: tuple[Preference, ...] = ()
    unread: int = 0
    usage: Usage = field(default_factory=Usage)


def recount(store: VoiceStore, *, now: datetime, model: Model | None = None) -> Counted:
    """Count the evidence for each rule, and save it with the rules if it changed.

    Given a model, the edits and paragraphs it hasn't judged against the rules code can't check are
    put to it first, up to the voice's `judgments`, and its verdicts kept. Samples that can't be
    read are left out, and the edits counted without them. The word swaps and cuts are counted too,
    and come back as candidates, less the ones held back (`voice_learner.core.graduation`); a
    graduate the person has taken out is recorded. Edits given no reason are read for the
    preferences they show, up to the voice's `inferences`. The person's edits to the rules and the
    essence are recorded and saved pinned, whether or not a count changed; a save made for them
    alone that fails is said in `skipped`.
    """
    _check_time(now)
    counted, voice, rules, removed = _tally(store, now, model)
    kept = _keep(store, voice, rules, now)
    if kept.failed:
        raise LearningError(kept.failed)
    _record_removed(store, removed)
    skipped = "; ".join(filter(None, [counted.skipped, *kept.noted])) or None
    return replace(counted, pinned=kept.rules, pinned_claims=kept.claims, skipped=skipped)


def _tally(
    store: VoiceStore, now: datetime, model: Model | None, *, reading: bool = True
) -> tuple[Counted, Voice, Document[RuleData], list[Graduation]]:
    """Judge what waits, count everything, and find what the person took out of the rules.

    With `reading` False, the edits given no reason aren't put to the model, and wait.

    Returns the counts and candidates, the voice as read, its rules with the counts in them, and a
    record of each graduate taken out.
    """
    try:
        voice = store.load()
        entries = store.questions.read()
        recorded = store.pairs.read()
    except (ValueError, OSError) as error:
        raise LearningError(f"the evidence can't be counted: {_cause(error)}") from error
    problems: list[str] = []
    try:
        samples = store.samples()
    except (ValueError, OSError) as error:
        samples = []
        problems.append(
            f"the samples can't be read, and only the edits are counted: {_cause(error)}"
        )
    pairs = learnable(recorded, entries)
    verdicts, judged, waiting, usage = _judged(store, voice, pairs, samples, model, now, problems)
    counts = count(
        voice,
        pairs,
        samples,
        decided=_decided(recorded, entries),
        judged=verdicts,
        judged_rules=judged_rules(voice),
    )
    rules = with_counts(voice.rules, counts)
    read = _inferred(
        store, voice, _unexplained(pairs, entries), model if reading else None, now, problems
    )
    threshold = voice.settings.graduate_after
    found = candidates(voice, pairs, threshold=threshold)
    removed: list[Graduation] = []
    try:
        records = store.graduations.read()
    except (ValueError, OSError) as error:
        problems.append(
            f"the graduations can't be read, and candidates aren't held back: {_cause(error)}"
        )
        eligible, records = found, []
    else:
        eligible, removed = review(
            found, records, voice.rules, counts=taken_out(pairs), threshold=threshold, now=now
        )
    preferences: list[Preference] = []
    if read.counted:
        preferences, gone = review_preferences(
            read.preferences, records, voice.rules, threshold=threshold, now=now
        )
        removed += gone
    skipped = "; ".join(problems) or None
    counted = Counted(
        counts,
        tuple(eligible),
        tuple(removed),
        skipped=skipped,
        judged=judged,
        waiting=waiting,
        inferred=read.inferred,
        preferences=tuple(preferences),
        unread=read.unread,
        usage=usage + read.usage,
    )
    return counted, voice, rules, removed


def _unexplained(pairs: list[Pair], entries: list[Question | Answer]) -> list[Pair]:
    """The pairs given no reason: none with the learn, and none as the answer to a question."""
    asked = {key for entry in entries if isinstance(entry, Question) for key in entry.pairs}
    return [pair for pair in pairs if pair.reason is None and pair.id not in asked]


@dataclass(frozen=True, slots=True)
class _Shown:
    """The preferences the record shows, after a round of inferring.

    `counted` is False when there are no counts to go by: inferring is off, or its record can't be
    read. `inferred` are the preferences the round found.
    """

    counted: bool = False
    preferences: list[Preference] = field(default_factory=list)
    inferred: tuple[Preference, ...] = ()
    unread: int = 0
    usage: Usage = field(default_factory=Usage)


def _inferred(
    store: VoiceStore,
    voice: Voice,
    pairs: list[Pair],
    model: Model | None,
    now: datetime,
    problems: list[str],
) -> _Shown:
    """The preferences the edits show, after asking the model about what waits, when it can be.

    With the voice's `inferences` at 0 nothing is asked or counted. Inferences that can't be read
    count as none, and nothing is asked until they can be; new ones that can't be kept count this
    once. `problems` says so.
    """
    at_most = voice.settings.inferences
    if not at_most:
        return _Shown()
    try:
        kept = store.preferences.read()
    except (ValueError, OSError) as error:
        problems.append(
            "the preferences can't be read; none are counted and no edit is read for one until "
            f"they can be: {_cause(error)}"
        )
        return _Shown()
    known = tally(kept, pairs)
    batches = unread_edits(kept, pairs)
    if not batches or model is None:
        return _Shown(True, known, unread=sum(map(len, batches)))
    read = infer(voice, batches, known, model, at_most=at_most, now=now, tries=failures(kept))
    if read.failed is not None:
        problems.append(read.failed)
    if read.inferences:
        try:
            store.preferences.append(read.inferences)
        except OSError as error:
            problems.append(f"what the edits show can't be kept: {_cause(error)}")
    kept += read.inferences
    preferences = tally(kept, pairs)
    named = {showing.title.casefold() for one in read.inferences for showing in one.showings}
    return _Shown(
        True,
        preferences,
        tuple(p for p in preferences if p.title.casefold() in named),
        sum(map(len, unread_edits(kept, pairs))),
        read.usage,
    )


def preferences_on_record(store: VoiceStore) -> list[Preference]:
    """Every preference the voice's edits have shown, with its counts, the highest net first.

    None, with the voice's `inferences` at 0. Nothing is asked and nothing is written.
    """
    if not _load(store).settings.inferences:
        return []
    entries = _entries(store)
    pairs = _unexplained(learnable(_pairs(store), entries), entries)
    try:
        return tally(store.preferences.read(), pairs)
    except (ValueError, OSError) as error:
        raise LearningError(f"the preferences can't be read: {_cause(error)}") from error


def _judged(
    store: VoiceStore,
    voice: Voice,
    pairs: list[Pair],
    samples: list[Sample],
    model: Model | None,
    now: datetime,
    problems: list[str],
) -> tuple[dict[tuple[str, str], bool], int, int, Usage]:
    """The model's verdicts that hold, after asking it about what waits, when it can be asked.

    Returns the verdicts by text and rule, how many items were judged now, how many still wait, and
    what the judging used. With the voice's `judgments` at 0 nothing is asked or counted, and
    everything waits. Judgments that can't be read count as none, and nothing is asked until they
    can be; new ones that can't be kept count this once. `problems` says so.
    """
    shown = judged_rules(voice)
    at_most = voice.settings.judgments
    readable = True
    try:
        verdicts = valid(store.judgments.read(), shown) if at_most else {}
    except (ValueError, OSError) as error:
        verdicts, readable = {}, False
        problems.append(
            "the judgments can't be read; none are counted and nothing is judged until they "
            f"can be: {_cause(error)}"
        )
    items = pending(voice, pairs, samples, verdicts)
    if not items or model is None or not at_most or not readable:
        return verdicts, 0, len(items), Usage()
    judged = judge(voice, items, model, judged=verdicts, at_most=at_most, now=now)
    if judged.failed is not None:
        problems.append(judged.failed)
    if judged.judgments:
        try:
            store.judgments.append(judged.judgments)
        except OSError as error:
            problems.append(f"the verdicts can't be kept: {_cause(error)}")
    verdicts = {**verdicts, **{(j.text, j.rule): j.breaks for j in judged.judgments}}
    return verdicts, judged.done, len(items) - judged.done, judged.usage


def _record_removed(store: VoiceStore, removed: list[Graduation]) -> None:
    if removed:
        try:
            store.graduations.append(removed)
        except OSError as error:
            message = f"the graduates taken out can't be recorded: {_cause(error)}"
            raise LearningError(message) from error


@dataclass(frozen=True, slots=True)
class _Kept:
    """What a count saved: the rules and claims pinned, and what couldn't be saved.

    `failed` says why the counts couldn't be saved, and `noted` why the person's edits couldn't be,
    when they were saved alone.
    """

    rules: tuple[str, ...] = ()
    claims: tuple[str, ...] = ()
    failed: str | None = None
    noted: tuple[str, ...] = ()


def _keep(store: VoiceStore, voice: Voice, rules: Document[RuleData], now: datetime) -> _Kept:
    """Save the counted rules, and the person's edits to the rules and the essence, pinned.

    The rules are saved when the counts changed them or the person edited them, and the essence
    when the person edited it. A save made for the person's edits alone leaves a read-only
    document as it is.
    """
    pinned: tuple[str, ...] = ()
    claims: tuple[str, ...] = ()
    failed: str | None = None
    noted: list[str] = []
    counted = rules is not voice.rules
    try:
        written = store.written_rules()
        if counted or edited(rules, written):
            pinned = _save(store, rules, written, now)
    except (ValueError, OSError) as error:
        if counted:
            failed = f"the evidence can't be saved: {_cause(error)}"
        elif not isinstance(error, ReadOnlyError):
            noted.append(f"the person's edits to the rules can't be saved: {_cause(error)}")
    try:
        written = store.written_essence()
        if edited(voice.essence, written):
            noticed = notice_essence(voice.essence, written, now=now)
            if noticed.pairs:
                store.pairs.append(noticed.pairs)
            store.save_essence(noticed.document)
            claims = noticed.pinned
    except ReadOnlyError:
        pass
    except (ValueError, OSError) as error:
        noted.append(f"the person's edits to the essence can't be saved: {_cause(error)}")
    return _Kept(pinned, claims, failed, tuple(noted))


def _save(
    store: VoiceStore, rules: Document[RuleData], written: str | None, now: datetime
) -> tuple[str, ...]:
    """Save the rules, the person's edits since `written` recorded first and pinned in them.

    Returns the titles pinned. Raises ValueError or OSError: the copy can't be read as rules, or
    the edits can't be recorded, or the rules can't be saved.
    """
    noticed = notice_rules(rules, written, now=now)
    if noticed.pairs:
        store.pairs.append(noticed.pairs)
    store.save_rules(noticed.document)
    return noticed.pinned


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


def _counted(
    store: VoiceStore, now: datetime, model: Model | None, *, reading: bool = True
) -> Counted:
    """Count again, saving what can be saved; `skipped` says what went wrong, when anything did.

    Counts that can't be saved, or removals that can't be recorded, leave the rest counted.
    """
    try:
        counted, voice, rules, removed = _tally(store, now, model, reading=reading)
    except LearningError as error:
        return Counted({}, skipped=str(error))
    kept = _keep(store, voice, rules, now)
    problems = [p for p in (counted.skipped, kept.failed, *kept.noted) if p]
    try:
        _record_removed(store, removed)
    except LearningError as error:
        problems.append(str(error))
    skipped = "; ".join(problems) or None
    return replace(counted, pinned=kept.rules, pinned_claims=kept.claims, skipped=skipped)


@dataclass(frozen=True, slots=True)
class Consolidated:
    """What a consolidation did.

    The candidates it graduated and the ones the replay gate vetoed; the graduates it found taken
    out; the candidates it skipped, each with why; the rules and the claims the person edited,
    pinned now; why the evidence wasn't counted again after it, when it couldn't be; the edits and
    paragraphs the model judged in the recount, and those still waiting; the candidates still open
    after it, and the `preferences`; how many edits given no reason are `unread`, which a learn
    reads and a consolidation doesn't; and what the gate and the judging used. A preference
    graduated, vetoed or taken out is a `Graduation` with `preference` set.
    """

    graduated: tuple[Graduation, ...] = ()
    vetoed: tuple[Graduation, ...] = ()
    removed: tuple[Graduation, ...] = ()
    skipped: tuple[tuple[str, str], ...] = ()
    pinned: tuple[str, ...] = ()
    pinned_claims: tuple[str, ...] = ()
    uncounted: str | None = None
    judged: int = 0
    waiting: int = 0
    candidates: tuple[Candidate, ...] = ()
    preferences: tuple[Preference, ...] = ()
    unread: int = 0
    usage: Usage = field(default_factory=Usage)


def consolidate(store: VoiceStore, *, now: datetime, model: Model | None = None) -> Consolidated:
    """Graduate the candidates the replay gate lets through into the rules, and record them all.

    The phrases go first, then the preferences, each into the rules as the ones before left them.
    With the voice's `replays` at 0 the gate is off, and candidates graduate with no model. The
    person's edits to the rules are noticed first, and pinned before anything graduates. The rules
    are saved first, with those edits recorded just before, and the graduations after: rules that
    can't be saved record no graduation, and rules that are read-only are refused before the gate
    asks the model anything. Rules saved for the person's edits alone are left to the count after it
    when they can't be. Preferences that can't be read graduate none, and `uncounted` says so.
    """
    _check_time(now)
    try:
        voice = store.load()
        entries = store.questions.read()
        recorded = store.pairs.read()
        records = store.graduations.read()
        written = store.written_rules()
        noticed = notice_rules(voice.rules, written, now=now)
    except (ValueError, OSError) as error:
        raise LearningError(f"the voice can't be read: {_cause(error)}") from error
    settings = voice.settings
    pairs = learnable(recorded, entries)
    found = candidates(voice, pairs, threshold=settings.graduate_after)
    eligible, removed = review(
        found,
        records,
        voice.rules,
        counts=taken_out(pairs),
        threshold=settings.graduate_after,
        now=now,
    )
    # A record that can't be read is said by the count at the end, which reads it again.
    shown = _inferred(store, voice, _unexplained(pairs, entries), None, now, [])
    ready: list[Preference] = []
    if shown.counted:
        ready, gone = review_preferences(
            shown.preferences,
            records,
            voice.rules,
            threshold=settings.graduate_after,
            now=now,
        )
        removed += gone
    if eligible or ready:
        try:
            store.check_rules()
        except ReadOnlyError as error:
            message = f"the rules can't be saved: {_cause(error)}; no graduation was recorded"
            raise LearningError(message) from error
    rules = noticed.document
    graduated: list[Graduation] = []
    vetoed: list[Graduation] = []
    skipped: list[tuple[str, str]] = []
    usage = Usage()
    for candidate in eligible:
        try:
            updated, title = with_graduated(replace(voice, rules=rules), candidate)
        except ValueError as error:
            skipped.append((candidate.phrase, str(error)))
            continue
        alternatives = tuple(alternative for alternative, _ in candidate.swapped_for)
        distances = None
        if settings.replays and settings.cut_pass:
            if model is None:
                skipped.append((candidate.phrase, "no model to run the replay gate"))
                continue
            try:
                gated = gate(
                    candidate,
                    voice=replace(voice, rules=rules),
                    rules=updated,
                    pairs=pairs,
                    model=model,
                    replays=settings.replays,
                )
            except ModelError as error:
                usage += error.usage
                skipped.append((candidate.phrase, f"the replay gate's model failed: {error}"))
                continue
            usage += gated.usage
            distances = gated.distances
            if gated.vetoed:
                vetoed.append(
                    Graduation(
                        Outcome.VETOED,
                        candidate.phrase,
                        alternatives,
                        title,
                        candidate.taken_out,
                        now,
                        distances,
                    )
                )
                continue
        rules = updated
        graduated.append(
            Graduation(
                Outcome.GRADUATED,
                candidate.phrase,
                alternatives,
                title,
                candidate.taken_out,
                now,
                distances,
            )
        )
    for preference in ready:
        try:
            updated, title = with_preference(replace(voice, rules=rules), preference, now)
        except ValueError as error:
            skipped.append((preference.title, str(error)))
            continue
        replayed: Gated | None = None
        if settings.replays:
            if model is None:
                skipped.append((preference.title, "no model to run the replay gate"))
                continue
            try:
                replayed = gate_preference(
                    preference,
                    voice=replace(voice, rules=rules),
                    pairs=pairs,
                    model=model,
                    replays=settings.replays,
                )
            except ModelError as error:
                usage += error.usage
                skipped.append((preference.title, f"the replay gate's model failed: {error}"))
                continue
            usage += replayed.usage
        if replayed is not None and replayed.vetoed:
            vetoed.append(_settled(Outcome.VETOED, preference, title, replayed, now))
            continue
        rules = updated
        graduated.append(_settled(Outcome.GRADUATED, preference, title, replayed, now))
    changed = rules is not noticed.document
    saved = False
    if changed or edited(voice.rules, written):
        try:
            if noticed.pairs:
                store.pairs.append(noticed.pairs)
            store.save_rules(rules)
            saved = True
        except (ValueError, OSError) as error:
            if changed:
                _keep_vetoes(store, vetoed)
                message = f"the rules can't be saved: {_cause(error)}; no graduation was recorded"
                raise LearningError(message, usage=usage) from error
    if removed or graduated or vetoed:
        try:
            store.graduations.append([*removed, *graduated, *vetoed])
        except OSError as error:
            saved_now = "the rules are saved; " if saved else ""
            message = f"{saved_now}the record of what graduated can't be kept: {_cause(error)}"
            raise LearningError(message, usage=usage) from error
    counted = _counted(store, now, model, reading=False)
    return Consolidated(
        tuple(graduated),
        tuple(vetoed),
        tuple(removed) + counted.removed,
        tuple(skipped),
        (noticed.pinned if saved else ()) + counted.pinned,
        counted.pinned_claims,
        counted.skipped,
        counted.judged,
        counted.waiting,
        counted.candidates,
        counted.preferences,
        counted.unread,
        usage + counted.usage,
    )


def _keep_vetoes(store: VoiceStore, vetoed: list[Graduation]) -> None:
    """Record the vetoes of a consolidation whose rules couldn't be saved.

    The gate was paid for, and a veto stands whatever became of the rules. A record that can't be
    kept either is left out: the rules are what the person is told about.
    """
    try:
        store.graduations.append(vetoed)
    except OSError:
        return


def _settled(
    outcome: Outcome, preference: Preference, rule: str, gated: Gated | None, now: datetime
) -> Graduation:
    """The record of a preference graduated or vetoed."""
    return Graduation(
        outcome,
        preference.title,
        (),
        rule,
        preference.shown,
        now,
        gated.distances if gated is not None else None,
        preference=True,
        conflict=gated.conflict if gated is not None else None,
    )


def _automatic(
    store: VoiceStore, model: Model | None, now: datetime
) -> tuple[Consolidated | None, str | None, Usage]:
    """Consolidate after a learn, when the voice says to.

    Returns what it did, or why it couldn't, and what it used.
    """
    try:
        automatic = store.load().settings.graduation == "automatic"
    except VoiceFormatError:
        return None, None, Usage()
    if not automatic:
        return None, None, Usage()
    try:
        consolidated = consolidate(store, now=now, model=model)
    except LearningError as error:
        return None, str(error), error.usage
    return consolidated, None, consolidated.usage


def _cause(error: ValueError | OSError) -> str:
    """What went wrong, naming the file when it was a file."""
    if isinstance(error, OSError) and error.strerror:
        return f"{error.filename}: {error.strerror}" if error.filename else error.strerror
    return str(error)


def learnable(pairs: Iterable[Pair], entries: Iterable[Question | Answer]) -> list[Pair]:
    """The pairs the learner learns from: all but the one-offs and those waiting on an answer.

    The person's edits to the voice's own rules and essence are kept from it too.
    """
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
        if pair.channel is Channel.LAYER_EDIT or _one_off(pair.reason, pair.context.get(READ_AS)):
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
    if reason is None and voice is not None and voice.settings.ask_broken_rules:
        questions += _broken(voice, pairs, now)
    pinned = _save_rules(store, read, now)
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
    counted = _counted(store, now, model)
    consolidated, unconsolidated, spent = _automatic(store, model, now)
    uncounted, offered, removed = counted.skipped, counted.candidates, counted.removed
    judged, waiting = counted.judged, counted.waiting
    pinned += counted.pinned
    claims = counted.pinned_claims
    preferences = counted.preferences
    if consolidated is not None:
        # Worked out from the learn's own count: the consolidation's may not have run.
        settled = {
            graduate.phrase.casefold()
            for graduate in consolidated.graduated + consolidated.vetoed
            if graduate.preference
        }
        preferences = tuple(p for p in preferences if p.title.casefold() not in settled)
        uncounted, offered = consolidated.uncounted, consolidated.candidates
        removed += consolidated.removed
        pinned += consolidated.pinned
        claims += consolidated.pinned_claims
        judged, waiting = judged + consolidated.judged, max(waiting - consolidated.judged, 0)
    return Learned(
        pairs=pairs,
        added=added,
        read_as=read.reading if read is not None else None,
        rule=read.rule if read is not None else None,
        rule_added=read is not None and read.added,
        questions=tuple(questions),
        unchecked=unchecked,
        uncounted=uncounted,
        judged=judged,
        waiting=waiting,
        candidates=offered,
        removed=removed,
        pinned=pinned,
        pinned_claims=claims,
        inferred=counted.inferred,
        preferences=preferences,
        unread=counted.unread,
        consolidated=consolidated,
        unconsolidated=unconsolidated,
        usage=usage + counted.usage + spent,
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


def _save_rules(store: VoiceStore, read: Read | None, now: datetime) -> tuple[str, ...]:
    """Save the rules as a reason changed them, before anything is recorded.

    The person's edits to them are recorded first and pinned; returns the titles pinned.
    """
    if read is None or read.rules is None:
        return ()
    try:
        return _save(store, read.rules, store.written_rules(), now)
    except (ValueError, OSError) as error:
        cause = error.strerror if isinstance(error, OSError) else str(error)
        message = f"the rule {read.rule!r} couldn't be saved: {cause}"
        raise LearningError(
            f"{message}; the learn's edits weren't recorded", usage=read.usage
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
