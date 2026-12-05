"""The agents PRELUDE's users edit.

`Cold` is PRELUDE's no-learning agent: the model's answer to the task's prompt, and the baseline
every other number is set against. `InVoice` takes a cold agent's answer and rewrites it in a voice
with `rewrite_in_place`, the package's own verb, cut pass and all, with the model the voice's
settings name. Given the cold run's agent, the two differ only by the rewrite, which is what the
eval measures. An answer names the model of the cold answer and of the text that went in.

Every agent has `learn`, called with the user's edit after each message. Neither learns yet; the
learner plugs in there.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol

from voice_eval.prelude.failures import UnfinishedError
from voice_eval.prelude.tasks import SYSTEM, Message, Task
from voice_learner.adapters.workspace_memory import MemoryWorkspace
from voice_learner.core.voice import Voice
from voice_learner.core.writing import WritingError, rewrite_in_place
from voice_learner.ports.model import Model, ModelError, Usage

DOCUMENT = "answer.md"


@dataclass(frozen=True, slots=True)
class Answer:
    """What an agent wrote for a message, the cold answer it started from, the models, the usage."""

    text: str
    draft: str
    usage: Usage
    draft_model: str
    model: str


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
        )

    def learn(self, message: Message, before: str, after: str) -> None:
        """Learn nothing yet: the voice stays as it was given."""
