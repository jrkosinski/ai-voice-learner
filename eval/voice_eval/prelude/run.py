"""PRELUDE's loop: each message answered by the agent, edited by the user, costed, learned from.

A message whose answer or edit fails is recorded with the error, what it used and what it had made,
and the run goes on; it counts as failed, and the mean cost leaves it out. PRELUDE retried a
failing call until it worked. After `STOP_AFTER` failures in a row the run stops: a failure that
keeps coming back, a wrong model name or an outage, would be paid for again on every message. A
learn that fails after the edit is recorded on the message, which keeps its cost: the user's edit
was made and measured, whatever the agent made of it. It counts toward the stop all the same; a
learner that fails on every message is the same outage.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Protocol

from voice_eval.prelude.agents import Agent, Answer
from voice_eval.prelude.cost import edit_cost
from voice_eval.prelude.failures import UnfinishedError
from voice_eval.prelude.tasks import Message, Task
from voice_eval.prelude.user import Edit
from voice_learner.core.learning import LearningError
from voice_learner.core.writing import WritingError
from voice_learner.ports.model import ModelError, Usage

STOP_AFTER = 3


class Editor(Protocol):
    """Whoever edits the agent's text: PRELUDE's simulated user, in a run."""

    def edit(self, message: Message, text: str) -> Edit:
        """Judge the text, and revise it if it falls short."""
        ...


@dataclass(frozen=True, slots=True)
class Record:
    """One message of a run: what was written, what the user made of it, the cost, the usage.

    `rewritten` says whether the cold answer was rewritten. `row` finds the article in its source
    again, and `fingerprint`, the start of the article's
    SHA-256, says whether the row found is still the same article. `draft_model` wrote the cold
    answer, `model` the answer, and `user_model` the user's last word. `writer` counts what the
    agent used answering and learning; `learning` says why the learning failed, when it did, for a
    message that still finished.
    """

    index: int
    source: str
    preference: str
    article: str
    row: int | None = None
    fingerprint: str | None = None
    draft: str | None = None
    answer: str | None = None
    draft_model: str | None = None
    model: str | None = None
    rewritten: bool | None = None
    user_model: str | None = None
    edited: str | None = None
    accepted: bool | None = None
    judgement: str | None = None
    cost: int | None = None
    writer: Usage = field(default_factory=Usage)
    user: Usage = field(default_factory=Usage)
    error: str | None = None
    learning: str | None = None

    def to_json(self, *, articles: bool = True) -> str:
        """The record as one line of JSON; without its article, unless `articles`."""
        data = asdict(self)
        if not articles:
            del data["article"]
        return json.dumps(data, ensure_ascii=False)


@dataclass(frozen=True, slots=True)
class Summary:
    """A run in brief: the messages, how many failed, were accepted or were rewritten, the cost.

    `rewritten` counts the answers rewritten before they went to the user: a samples run sends a
    user's first answer cold, with no samples to go on. `unlearned` counts the messages whose edit
    the agent failed to learn from.
    """

    messages: int
    failed: int
    accepted: int
    rewritten: int
    mean_cost: float | None
    writer: Usage
    user: Usage
    unlearned: int = 0


def run(task: Task, messages: Iterable[Message], agent: Agent, user: Editor) -> Iterator[Record]:
    """Run the task's messages through the agent and the user, one record each, as they finish."""
    in_a_row = 0
    for index, message in enumerate(messages):
        record = _message(task, index, message, agent, user)
        yield record
        failed = record.error is not None or record.learning is not None
        in_a_row = in_a_row + 1 if failed else 0
        if in_a_row == STOP_AFTER:
            return


def summarize(records: Sequence[Record]) -> Summary:
    """Count the run's messages and average the cost over those that finished."""
    costs = [record.cost for record in records if record.cost is not None]
    return Summary(
        messages=len(records),
        failed=sum(record.error is not None for record in records),
        accepted=sum(record.accepted is True for record in records),
        rewritten=sum(record.rewritten is True for record in records),
        mean_cost=sum(costs) / len(costs) if costs else None,
        writer=sum((record.writer for record in records), Usage()),
        user=sum((record.user for record in records), Usage()),
        unlearned=sum(record.learning is not None for record in records),
    )


def _message(task: Task, index: int, message: Message, agent: Agent, user: Editor) -> Record:
    fingerprint = hashlib.sha256(message.article.encode("utf-8")).hexdigest()[:16]
    record = Record(
        index, message.source, message.preference, message.article, message.row, fingerprint
    )
    try:
        answer = agent.answer(task, message)
    except UnfinishedError as error:
        return replace(record, draft=error.draft, writer=error.usage, error=str(error))
    except (ModelError, WritingError) as error:
        return replace(record, writer=error.usage, error=str(error))
    record = _answered(record, answer)
    try:
        edit = user.edit(message, answer.text)
    except UnfinishedError as error:
        return replace(record, judgement=error.judgement, user=error.usage, error=str(error))
    except (ModelError, WritingError) as error:
        return replace(record, user=error.usage, error=str(error))
    learning = None
    try:
        learned = agent.learn(message, answer.text, edit.text)
    except (LearningError, ModelError) as error:
        learned, learning = error.usage, str(error)
    return replace(
        record,
        edited=edit.text,
        accepted=edit.accepted,
        judgement=edit.judgement,
        cost=edit_cost(answer.text, edit.text),
        writer=record.writer + learned,
        user=edit.usage,
        user_model=edit.model,
        learning=learning,
    )


def _answered(record: Record, answer: Answer) -> Record:
    return replace(
        record,
        draft=answer.draft,
        answer=answer.text,
        writer=answer.usage,
        draft_model=answer.draft_model,
        model=answer.model,
        rewritten=answer.rewritten,
    )
