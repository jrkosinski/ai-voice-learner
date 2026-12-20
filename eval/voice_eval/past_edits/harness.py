"""The past-edits eval: a writer's held-out edits, scored cold, in a learned voice, after samples.

The voice is built first. It starts from a voice's rules, the training pairs are learned into it
oldest first with `learn_from_texts`, the package's own verb, and one consolidation follows, with
the model, for the replay gate: what the writer's edits show often enough graduates into the rules,
unless replaying their edits with the rule in place made them worse. A learn with no reason asks
the model nothing; building costs the gate's calls alone.

Then each held-out pair, a draft the model wrote and what the writer made of it, is scored three
ways, in the tokens of PRELUDE's cost: the draft as it came against the writer's version, the cold
cost; the draft rewritten in the voice against it; and the draft rewritten after samples of the
writer's own writing against it, the latest texts the writer revised in the training set, as
PRELUDE's `Samples` agent keeps them.

The writer's version answers the cold draft, not the rewrite: nobody edited the rewrite. So a
rewrite pays for every token it changed that the writer would have left, as well as for what it
left that the writer changed. The measure is conservative for the voice and the samples alike; a
cost under the cold one means the rewrite moved the draft toward the writer's version by more than
it moved it elsewhere.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime

from voice_eval.prelude.cost import edit_cost
from voice_eval.prelude.run import STOP_AFTER
from voice_eval.rewrites import SAMPLES_KEPT, after_samples, in_voice
from voice_learner.core.learning import consolidate, learn_from_texts, recount
from voice_learner.core.pairs import Pair
from voice_learner.core.voice import Voice
from voice_learner.core.writing import WritingError
from voice_learner.ports.model import Model, ModelError, Usage
from voice_learner.ports.voices import VoiceStore


@dataclass(frozen=True, slots=True)
class Built:
    """What building the voice did: the pairs it took in, what graduated, what the gate vetoed.

    `questioned` counts the pairs set aside behind a question the learner asked, about an edit that
    breaks a rule, which count toward nothing until it's answered; nothing answers it here. The
    voice `eval/run_past_edits.py` builds has the question off, and sets none aside.
    `candidates` counts the patterns still waiting after the consolidation, the preferences that are
    ready among them. `problems` says why a candidate was skipped, the gate's model failing among
    them, and `uncounted` what went wrong while the edits were read and counted. `usage` is the
    gate's and the reading's.
    """

    learned: int
    graduated: tuple[str, ...]
    vetoed: tuple[str, ...]
    candidates: int
    usage: Usage
    problems: tuple[str, ...] = ()
    questioned: int = 0
    uncounted: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Trial:
    """One held-out pair: the draft, the writer's version, and the three costs.

    `voice` and `samples` are the two rewrites, each with its cost against the writer's version and
    the model that wrote it, or the error that stopped it. `writer` is what both rewrites used.
    """

    index: int
    pair: str
    section: str | None
    before: str
    after: str
    cold: int
    voice: str | None = None
    voice_cost: int | None = None
    voice_model: str | None = None
    voice_error: str | None = None
    samples: str | None = None
    samples_cost: int | None = None
    samples_model: str | None = None
    samples_error: str | None = None
    writer: Usage = field(default_factory=Usage)

    @property
    def failed(self) -> bool:
        """Whether either rewrite failed."""
        return self.voice_error is not None or self.samples_error is not None

    def to_json(self) -> str:
        """The trial as one line of JSON."""
        return json.dumps(asdict(self), ensure_ascii=False)


@dataclass(frozen=True, slots=True)
class Summary:
    """The trials in brief: how many, how many scored every way, and each arm's mean cost.

    The means are over the pairs every arm finished: the three compare like with like.
    """

    pairs: int
    scored: int
    failed: int
    cold: float | None
    voice: float | None
    samples: float | None
    writer: Usage


def build(store: VoiceStore, pairs: Iterable[Pair], model: Model | None, *, now: datetime) -> Built:
    """Learn the pairs into the voice, oldest first and each at its own time, then consolidate.

    A learn that fails raises its `LearningError`; so does a consolidation that can't read or save
    the voice. The gate's model failing skips the candidate, and is reported as a problem. The pairs
    are learned with no model; a voice that infers has the model read what they show before it
    consolidates.
    """
    learned = 0
    questioned: set[str] = set()
    for pair in sorted(pairs, key=lambda pair: pair.recorded_at):
        done = learn_from_texts(
            pair.before, pair.after, store=store, now=pair.recorded_at, context=pair.context
        )
        learned += done.added
        questioned.update(key for question in done.questions for key in question.pairs)
    usage = Usage()
    uncounted: list[str | None] = []
    if model is not None and store.load().settings.inferences:
        counted = recount(store, now=now, model=model)
        usage = counted.usage
        uncounted.append(counted.skipped)
    consolidated = consolidate(store, now=now, model=model)
    uncounted.append(consolidated.uncounted)
    return Built(
        learned,
        tuple(graduate.phrase for graduate in consolidated.graduated),
        tuple(graduate.phrase for graduate in consolidated.vetoed),
        len(consolidated.candidates) + len(consolidated.preferences),
        usage + consolidated.usage,
        tuple(f"{phrase}: {why}" for phrase, why in consolidated.skipped),
        len(questioned),
        tuple(dict.fromkeys(problem for problem in uncounted if problem)),
    )


def latest_samples(pairs: Iterable[Pair]) -> list[str]:
    """The writer's latest revisions in the set, oldest first, as many as `Samples` keeps."""
    ordered = sorted(pairs, key=lambda pair: pair.recorded_at)
    return [pair.after for pair in ordered[-SAMPLES_KEPT:]]


def trials(
    pairs: Sequence[Pair],
    *,
    voice: Voice,
    model: Model,
    samples: Sequence[str],
    now: Callable[[], datetime],
) -> Iterator[Trial]:
    """Score each held-out pair three ways, one trial each, as they finish.

    A rewrite that fails is recorded on its arm, and the other arm still runs. After `STOP_AFTER`
    pairs in a row with a failure the trials stop. With no samples, the draft stands in for its
    rewrite after them, as it would for a user with nothing revised yet.
    """
    in_a_row = 0
    for index, pair in enumerate(pairs):
        trial = Trial(
            index,
            pair.id,
            pair.context.get("section"),
            pair.before,
            pair.after,
            edit_cost(pair.before, pair.after),
        )
        trial = _in_voice(trial, pair, voice, model, now())
        trial = _after_samples(trial, pair, samples, model)
        yield trial
        in_a_row = in_a_row + 1 if trial.failed else 0
        if in_a_row == STOP_AFTER:
            return


def summarize(done: Sequence[Trial]) -> Summary:
    """Count the trials and average each arm's cost over the pairs every arm finished."""
    scored = [
        trial for trial in done if trial.voice_cost is not None and trial.samples_cost is not None
    ]
    return Summary(
        pairs=len(done),
        scored=len(scored),
        failed=sum(trial.failed for trial in done),
        cold=_mean([trial.cold for trial in scored]),
        voice=_mean([trial.voice_cost for trial in scored if trial.voice_cost is not None]),
        samples=_mean([trial.samples_cost for trial in scored if trial.samples_cost is not None]),
        writer=sum((trial.writer for trial in done), Usage()),
    )


def describe(what: Built | Summary) -> str:
    """The voice as built, or the trials in brief, in a line."""
    if isinstance(what, Built):
        left = f"{what.candidates} candidate{'' if what.candidates == 1 else 's'} left"
        return (
            f"{what.learned} pairs learned, {what.questioned} waiting on a question; graduated: "
            f"{_listed(what.graduated)}; vetoed: {_listed(what.vetoed)}; {left}"
        )
    means = (
        "no mean cost"
        if what.cold is None or what.voice is None or what.samples is None
        else f"mean cost: cold {what.cold:.1f}, in the voice {what.voice:.1f}, "
        f"after samples {what.samples:.1f}"
    )
    return (
        f"{what.pairs} held-out pair{'' if what.pairs == 1 else 's'}, {what.scored} scored every "
        f"way, {what.failed} failed; {means}"
    )


def _in_voice(trial: Trial, pair: Pair, voice: Voice, model: Model, now: datetime) -> Trial:
    try:
        written = in_voice(pair.before, voice=voice, model=model, now=now)
    except (ModelError, WritingError) as error:
        return replace(trial, voice_error=str(error), writer=trial.writer + error.usage)
    text = written.baseline.text.strip()
    return replace(
        trial,
        voice=text,
        voice_cost=edit_cost(text, pair.after),
        voice_model=written.baseline.model,
        writer=trial.writer + written.usage,
    )


def _after_samples(trial: Trial, pair: Pair, samples: Sequence[str], model: Model) -> Trial:
    if not samples:
        return replace(trial, samples=pair.before, samples_cost=trial.cold)
    try:
        completion = after_samples(pair.before, samples=samples, model=model)
    except (ModelError, WritingError) as error:
        return replace(trial, samples_error=str(error), writer=trial.writer + error.usage)
    text = completion.text.strip()
    return replace(
        trial,
        samples=text,
        samples_cost=edit_cost(text, pair.after),
        samples_model=completion.model,
        writer=trial.writer + completion.usage,
    )


def _mean(values: Sequence[int]) -> float | None:
    return sum(values) / len(values) if values else None


def _listed(phrases: Sequence[str]) -> str:
    return ", ".join(phrases) if phrases else "none"
