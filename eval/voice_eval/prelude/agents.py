"""The agents PRELUDE's users edit.

`Cold` is PRELUDE's no-learning agent: the model's answer to the task's prompt, and the baseline
every other number is set against. `InVoice` takes a cold agent's answer and rewrites it in a voice
with `rewrite_in_place`, the package's own verb, cut pass and all, with the model the voice's
settings name. `Samples` takes a cold answer and rewrites it after samples of the user's own
writing, the comparison the project's claim rests on: that edits teach more than samples. Given the
cold run's agent, each differs from it only by the rewrite, which is what the eval measures. An
answer names the model of the cold answer and of the text that went in.

The user is the message's source. PRELUDE's agents had to work out which user they served; here
each source's user is one person, as the package keeps one voice per person.

Every agent has `learn`, called with the user's edit after each message. `Samples` keeps the
user's revisions there; the others learn nothing yet, and the learner will plug in there.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol

from voice_eval.prelude.failures import UnfinishedError
from voice_eval.prelude.tasks import SYSTEM, Message, Task
from voice_learner.adapters.workspace_memory import MemoryWorkspace
from voice_learner.core.voice import Voice
from voice_learner.core.writing import WritingError, rewrite_in_place, rewrite_prompt, tagged
from voice_learner.ports.model import Model, ModelError, Usage

DOCUMENT = "answer.md"

# PRELUDE's in-context baselines showed the model five past examples.
SAMPLES_KEPT = 5
SAMPLES = (
    "You write in one person's voice. Below are samples of the person's own writing, each about "
    "something else: they show the voice. Take from them how the person writes, never what the "
    "samples say, and leave out anything in them that isn't the writing itself, such as a line "
    "introducing it.\n\n{samples}\n"
)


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

    def learn(self, message: Message, before: str, after: str) -> None:
        """Take in the user's edit of what was written for the message."""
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

    def learn(self, message: Message, before: str, after: str) -> None:
        """Learn nothing: the cold answer is the baseline."""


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
        cold = self.cold.answer(task, message)
        workspace = MemoryWorkspace({DOCUMENT: cold.text})
        try:
            written = rewrite_in_place(
                DOCUMENT, voice=self.voice, model=self.model, workspace=workspace, now=self.now()
            )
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

    def learn(self, message: Message, before: str, after: str) -> None:
        """Learn nothing yet: the voice stays as it was given."""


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
        system = SAMPLES.format(
            samples=tagged("samples", "\n".join(tagged("sample", text) for text in samples))
        )
        prompt = rewrite_prompt(cold.text)
        try:
            completion = self.model.complete(system=system, prompt=prompt)
        except ModelError as error:
            raise UnfinishedError(
                str(error), usage=cold.usage + error.usage, draft=cold.text
            ) from error
        usage = cold.usage + completion.usage
        if not completion.text.strip():
            raise UnfinishedError("the rewrite came back empty", usage=usage, draft=cold.text)
        return Answer(
            completion.text.strip(),
            cold.text,
            usage,
            draft_model=cold.model,
            model=completion.model,
            rewritten=True,
        )

    def learn(self, message: Message, before: str, after: str) -> None:
        """Keep the user's revision as a sample of their writing."""
        if after != before:
            self.samples[message.source].append(after)
