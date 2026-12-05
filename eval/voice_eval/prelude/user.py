"""PRELUDE's simulated user: a model with a hidden preference, judging and editing what it's given.

It's asked whether the agent's text suits its preference. A yes accepts the text as written;
anything else gets the text revised to suit. PRELUDE counted any answer holding "yes" anywhere as a
yes, which a long answer can trip ("Eyes on the format: no"); here the answer has to start with it,
past any punctuation or emphasis. A revision that fails keeps the verdict and what both calls used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from voice_eval.prelude.failures import UnfinishedError
from voice_eval.prelude.tasks import SYSTEM, Message, Task
from voice_learner.ports.model import Model, ModelError, Usage

YES = re.compile(r"[\W_]*yes(?![^\W_])", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Edit:
    """What the user made of a text: its version, whether it took it as written, why, and the cost.

    `model` names the model that gave the user's last answer.
    """

    text: str
    accepted: bool
    judgement: str
    usage: Usage
    model: str


class SimulatedUser:
    """A task's user, played by a model."""

    def __init__(self, model: Model, task: Task) -> None:
        """Play the task's users with this model."""
        self.model = model
        self.task = task

    def edit(self, message: Message, text: str) -> Edit:
        """Judge the text against the message's preference, and revise it if it falls short."""
        judged = self.model.complete(
            system=SYSTEM,
            prompt=self.task.judge.format(
                article=message.article, text=text, preference=message.preference
            ),
        )
        if YES.match(judged.text):
            return Edit(text, True, judged.text, judged.usage, model=judged.model)
        try:
            revised = self.model.complete(
                system=SYSTEM,
                prompt=self.task.revise.format(text=text, preference=message.preference),
            )
        except ModelError as error:
            usage = judged.usage + error.usage
            raise UnfinishedError(str(error), usage=usage, judgement=judged.text) from error
        usage = judged.usage + revised.usage
        return Edit(revised.text.strip(), False, judged.text, usage, model=revised.model)
