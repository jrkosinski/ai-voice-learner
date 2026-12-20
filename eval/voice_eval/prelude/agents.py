"""The agents PRELUDE's users edit.

`Cold` is PRELUDE's no-learning agent: the model's answer to the task's prompt, and the baseline
every other number is set against. `InVoice` takes a cold agent's answer and rewrites it in a voice
with `rewrite_in_place`, the package's own verb, cut pass and all, with the model the voice's
settings name. `Samples` takes a cold answer and rewrites it after samples of the user's own
writing, the comparison the project's claim rests on: that edits teach more than samples.
`Learning` is the package as a learner: a voice per user that starts empty, learns each edit as the
user makes it, and rewrites the cold answer once it holds something. Given the cold run's agent,
each differs from it only by the rewrite, which is what the eval measures. An answer names the
model of the cold answer and of the text that went in.

The user is the message's source. PRELUDE's agents had to work out which user they served; here
each source's user is one person, as the package keeps one voice per person.

Every agent has `learn`, called with the user's edit after each message, and returns what the
learning used, which the loop counts as the writer's: a learner's expense is part of its cost.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol

from voice_eval.prelude.failures import UnfinishedError
from voice_eval.prelude.tasks import SYSTEM, Message, Task
from voice_eval.rewrites import SAMPLES_KEPT, after_samples, in_voice
from voice_learner.core.documents import VoiceFormatError
from voice_learner.core.learning import LearningError, learn_from_texts
from voice_learner.core.voice import Settings, Voice
from voice_learner.core.writing import WritingError, system_prompt
from voice_learner.ports.model import Model, ModelError, Usage
from voice_learner.ports.voices import VoiceStore

__all__ = [
    "LEARNING",
    "SAMPLES_KEPT",
    "Agent",
    "Answer",
    "Cold",
    "InVoice",
    "Learning",
    "Samples",
]

# The settings of a voice the learning agent makes for a user: a pattern graduates after two
# learns, since a user has few messages, the gate stays on, and the model judges nothing, so
# that a run pays for the learning alone. The owner's choice, 12 December 2026. The question an
# edit that breaks a rule would file is off: nothing in a run answers it, and the edit would wait
# for good. The owner's choice, 13 December 2026.
LEARNING = Settings(
    name="learning",
    graduate_after=2,
    ask_broken_rules=False,
    graduation="automatic",
    judgments=0,
    inferences=0,
)

# How the core words a candidate skipped because the gate's model failed, in `Consolidated.skipped`.
GATE_FAILED = "the replay gate's model failed"


@dataclass(frozen=True, slots=True)
class Answer:
    """What an agent wrote for a message, the cold answer it started from, the models, the usage.

    `rewritten` says whether the cold answer was rewritten before it went to the user.
    """

    text: str
    draft: str
    usage: Usage
    draft_model: str
    model: str
    rewritten: bool = False


class Agent(Protocol):
    """Something that answers a task's messages and can learn from the user's edits."""

    def answer(self, task: Task, message: Message) -> Answer:
        """Write the task's text for the message."""
        ...

    def learn(self, message: Message, before: str, after: str) -> Usage:
        """Take in the user's edit of what was written for the message; return what it used."""
        ...


class Cold:
    """The model's answer to the task's prompt, as it comes."""

    def __init__(self, model: Model) -> None:
        """Answer with this model."""
        self.model = model

    def answer(self, task: Task, message: Message) -> Answer:
        """Ask the model, under PRELUDE's system prompt."""
        completion = self.model.complete(
            system=SYSTEM, prompt=task.prompt.format(article=message.article)
        )
        text = completion.text.strip()
        return Answer(
            text, text, completion.usage, draft_model=completion.model, model=completion.model
        )

    def learn(self, _message: Message, _before: str, _after: str) -> Usage:
        """Learn nothing: the cold answer is the baseline."""
        return Usage()


class InVoice:
    """A cold agent's answer, rewritten in a voice."""

    def __init__(
        self,
        cold: Cold,
        model: Model,
        voice: Voice,
        *,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        """Rewrite the cold agent's answers in the voice with this model."""
        self.cold = cold
        self.model = model
        self.voice = voice
        self.now = now

    def answer(self, task: Task, message: Message) -> Answer:
        """Rewrite the cold answer in the voice; a failure keeps the cold answer and its usage."""
        return _rewritten(self.cold.answer(task, message), self.voice, self.model, self.now())

    def learn(self, _message: Message, _before: str, _after: str) -> Usage:
        """Learn nothing: the voice stays as it was given."""
        return Usage()


class Samples:
    """A cold agent's answer, rewritten after samples of the user's own writing.

    Every text the user revised is a sample of their writing; one they accepted as written isn't.
    The latest `SAMPLES_KEPT` of each user's are kept, where PRELUDE's baselines took the past
    examples most like the article. With none yet, the cold answer goes as it is. The rewrite asks
    what `rewrite_in_place` asks, with the samples in place of a voice.
    """

    def __init__(self, cold: Cold, model: Model) -> None:
        """Rewrite the cold agent's answers after the samples with this model."""
        self.cold = cold
        self.model = model
        self.samples: defaultdict[str, deque[str]] = defaultdict(lambda: deque(maxlen=SAMPLES_KEPT))

    def answer(self, task: Task, message: Message) -> Answer:
        """Rewrite the cold answer after the user's samples; a failure keeps the cold answer."""
        cold = self.cold.answer(task, message)
        samples = self.samples.get(message.source)
        if not samples:
            return cold
        try:
            completion = after_samples(cold.text, samples=samples, model=self.model)
        except (ModelError, WritingError) as error:
            raise UnfinishedError(
                str(error), usage=cold.usage + error.usage, draft=cold.text
            ) from error
        return Answer(
            completion.text.strip(),
            cold.text,
            cold.usage + completion.usage,
            draft_model=cold.model,
            model=completion.model,
            rewritten=True,
        )

    def learn(self, message: Message, before: str, after: str) -> Usage:
        """Keep the user's revision as a sample of their writing."""
        if after != before:
            self.samples[message.source].append(after)
        return Usage()


class Learning:
    """A cold agent's answer, rewritten in a voice learned from the user's own edits.

    Each user has a voice of their own, made by `store_for` the first time their name comes up,
    with `LEARNING` as its settings. Until the voice holds something, the cold answer goes as it
    is. Each edit is learned with `learn_from_texts`, the package's own verb, and with graduation
    automatic the patterns in it graduate into the rules as the voice's settings say, the replay
    gate included; the next answer is rewritten under what graduated.
    """

    def __init__(
        self,
        cold: Cold,
        model: Model,
        store_for: Callable[[str], VoiceStore],
        *,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        """Rewrite the cold agent's answers in each user's voice, and learn, with this model."""
        self.cold = cold
        self.model = model
        self.store_for = store_for
        self.now = now

    def answer(self, task: Task, message: Message) -> Answer:
        """Rewrite the cold answer in the user's voice, once it holds something.

        A voice that can't be made or read fails the answer, with the cold draft kept.
        """
        cold = self.cold.answer(task, message)
        try:
            voice = self.store_for(message.source).load()
        except (VoiceFormatError, OSError) as error:
            raise UnfinishedError(str(error), usage=cold.usage, draft=cold.text) from error
        if not system_prompt(voice):
            return cold
        return _rewritten(cold, voice, self.model, self.now())

    def learn(self, message: Message, before: str, after: str) -> Usage:
        """Learn the user's edit into their voice; an edit that changed nothing teaches nothing.

        A learn that fails raises its `LearningError`, with what it used. So does one whose
        consolidation failed, or whose replay gate lost a candidate to a failing model: the learn
        kept the pair, and the voice learned nothing from it, which a run has to know.
        """
        if after == before:
            return Usage()
        try:
            store = self.store_for(message.source)
        except OSError as error:
            raise LearningError(f"the user's voice can't be made: {error}") from error
        learned = learn_from_texts(
            before,
            after,
            store=store,
            now=self.now(),
            context={"source": message.source},
            model=self.model,
        )
        problems = [learned.unconsolidated] if learned.unconsolidated is not None else []
        if learned.consolidated is not None:
            problems += [
                f"{phrase}: {why}"
                for phrase, why in learned.consolidated.skipped
                if why.startswith(GATE_FAILED)
            ]
        if problems:
            raise LearningError("; ".join(problems), usage=learned.usage)
        return learned.usage


def _rewritten(cold: Answer, voice: Voice, model: Model, now: datetime) -> Answer:
    try:
        written = in_voice(cold.text, voice=voice, model=model, now=now)
    except (ModelError, WritingError) as error:
        raise UnfinishedError(
            str(error), usage=cold.usage + error.usage, draft=cold.text
        ) from error
    return Answer(
        written.baseline.text.strip(),
        cold.text,
        cold.usage + written.usage,
        draft_model=cold.model,
        model=written.baseline.model,
        rewritten=True,
    )
