"""PRELUDE's loop: each message answered, edited by the user, costed and learned from."""

import hashlib
import json
from dataclasses import dataclass, field

import pytest

from voice_eval.prelude.agents import Answer
from voice_eval.prelude.failures import UnfinishedError
from voice_eval.prelude.run import Record, run, summarize
from voice_eval.prelude.tasks import SUMMARIZATION, Message, Task
from voice_eval.prelude.user import Edit
from voice_learner.core.learning import LearningError
from voice_learner.core.writing import WritingError
from voice_learner.ports.model import ModelRefusedError, Usage

MESSAGES = [
    Message(source="imdb", preference="question answering style", article=f"Review {n}.")
    for n in range(3)
]


@dataclass
class Agent:
    """An agent that answers each article with a script, or fails on the articles it's told to."""

    fail_on: set[str] = field(default_factory=set)
    learned: list[tuple[str, str, str]] = field(default_factory=list)

    def answer(self, task: Task, message: Message) -> Answer:
        """Answer the article, or fail on it."""
        assert task is SUMMARIZATION
        if message.article in self.fail_on:
            raise ModelRefusedError("refused", usage=Usage(output_tokens=7))
        return Answer(
            text=f"Summary of {message.article}",
            draft="Draft.",
            usage=Usage(output_tokens=3),
            draft_model="cold-model",
            model="voice-model",
            rewritten=message.article != "Review 0.",
        )

    def learn(self, message: Message, before: str, after: str) -> Usage:
        """Keep the edit, for nothing."""
        self.learned.append((message.article, before, after))
        return Usage()


@dataclass
class User:
    """A user that accepts the first text, revises the rest, and fails where it's told to."""

    fail_on: set[str] = field(default_factory=set)
    seen: int = 0

    def edit(self, message: Message, text: str) -> Edit:
        """Accept the first text, revise the rest, or fail."""
        if message.article in self.fail_on:
            raise WritingError("the user's model went away", usage=Usage(output_tokens=5))
        self.seen += 1
        if self.seen == 1:
            return Edit(text, True, "Yes.", Usage(output_tokens=1), model="user-model")
        return Edit(f"{text} Why?", False, "No.", Usage(output_tokens=2), model="user-model")


def test_every_message_gets_a_record_with_its_cost() -> None:
    agent = Agent()
    records = list(run(SUMMARIZATION, MESSAGES, agent, User()))
    assert [record.index for record in records] == [0, 1, 2]
    assert [record.cost for record in records] == [0, 2, 2]
    assert [record.accepted for record in records] == [True, False, False]
    assert records[1].edited == "Summary of Review 1. Why?"
    assert (records[1].draft, records[1].source) == ("Draft.", "imdb")
    assert records[1].writer == Usage(output_tokens=3)
    assert records[1].user == Usage(output_tokens=2)
    assert (records[1].draft_model, records[1].model) == ("cold-model", "voice-model")
    assert [record.rewritten for record in records] == [False, True, True]
    assert summarize(records).rewritten == 2
    assert records[1].user_model == "user-model"
    assert agent.learned[1] == ("Review 1.", "Summary of Review 1.", "Summary of Review 1. Why?")


def test_a_failed_answer_is_recorded_and_the_run_goes_on() -> None:
    agent = Agent(fail_on={"Review 0."})
    records = list(run(SUMMARIZATION, MESSAGES, agent, User()))
    assert records[0].error == "refused"
    assert (records[0].cost, records[0].answer) == (None, None)
    assert records[0].writer == Usage(output_tokens=7)
    assert records[1].error is None
    assert [learned[0] for learned in agent.learned] == ["Review 1.", "Review 2."]


def test_a_failed_edit_keeps_the_answer_and_what_both_sides_used() -> None:
    records = list(run(SUMMARIZATION, MESSAGES, Agent(), User(fail_on={"Review 1."})))
    assert records[1].error == "the user's model went away"
    assert records[1].answer == "Summary of Review 1."
    assert (records[1].writer, records[1].user) == (Usage(output_tokens=3), Usage(output_tokens=5))


def test_a_record_is_one_line_of_json() -> None:
    record = next(iter(run(SUMMARIZATION, MESSAGES, Agent(), User())))
    line = record.to_json()
    assert "\n" not in line
    data = json.loads(line)
    assert data["cost"] == 0
    assert data["writer"]["output_tokens"] == 3
    assert data["article"] == "Review 0."


def test_a_summary_averages_the_cost_over_the_messages_that_finished() -> None:
    records = list(run(SUMMARIZATION, MESSAGES, Agent(fail_on={"Review 2."}), User()))
    summary = summarize(records)
    assert (summary.messages, summary.failed, summary.accepted) == (3, 1, 1)
    assert summary.mean_cost == pytest.approx(1.0)
    assert summary.writer.output_tokens == 13
    assert summary.user.output_tokens == 3


def test_a_summary_of_nothing_finished_has_no_mean() -> None:
    record = Record(index=0, source="imdb", preference="p", article="a", error="refused")
    assert summarize([record]).mean_cost is None


FIVE = [
    Message(source="imdb", preference="question answering style", article=f"Review {n}.")
    for n in range(5)
]


def test_three_failures_in_a_row_stop_the_run() -> None:
    articles = {message.article for message in FIVE}
    records = list(run(SUMMARIZATION, FIVE, Agent(fail_on=articles), User()))
    assert [record.error for record in records] == ["refused"] * 3


def test_failures_with_a_success_between_them_dont_stop_the_run() -> None:
    agent = Agent(fail_on={"Review 0.", "Review 1.", "Review 3.", "Review 4."})
    assert len(list(run(SUMMARIZATION, FIVE, agent, User()))) == 5


def test_an_unfinished_answer_keeps_its_cold_draft() -> None:
    class Halfway(Agent):
        def answer(self, task: Task, message: Message) -> Answer:
            """Fail after the cold answer."""
            usage = Usage(output_tokens=4)
            raise UnfinishedError(f"cut off: {message.article}", usage=usage, draft=task.name)

    record = next(iter(run(SUMMARIZATION, MESSAGES, Halfway(), User())))
    assert (record.draft, record.writer, record.error) == (
        "summarization",
        Usage(output_tokens=4),
        "cut off: Review 0.",
    )


def test_an_unfinished_edit_keeps_the_verdict() -> None:
    class Halfway(User):
        def edit(self, message: Message, text: str) -> Edit:
            """Judge, then fail."""
            usage = Usage(output_tokens=6)
            raise UnfinishedError(f"cut off: {text}", usage=usage, judgement=message.preference)

    record = next(iter(run(SUMMARIZATION, MESSAGES, Agent(), Halfway())))
    assert (record.judgement, record.user, record.error) == (
        "question answering style",
        Usage(output_tokens=6),
        "cut off: Summary of Review 0.",
    )


def test_a_record_names_its_row_and_can_leave_its_article_out() -> None:
    message = Message(source="imdb", preference="p", article="A whole review.", row=41)
    record = next(iter(run(SUMMARIZATION, [message], Agent(), User())))
    assert record.row == 41
    assert json.loads(record.to_json())["article"] == "A whole review."
    without = json.loads(record.to_json(articles=False))
    assert "article" not in without
    assert (without["source"], without["row"]) == ("imdb", 41)
    expected = hashlib.sha256(b"A whole review.").hexdigest()[:16]
    assert record.fingerprint == without["fingerprint"] == expected


def test_what_learning_used_counts_as_the_writers() -> None:
    @dataclass
    class Learner(Agent):
        def learn(self, message: Message, before: str, after: str) -> Usage:
            """Bill the learn."""
            super().learn(message, before, after)
            return Usage(output_tokens=11)

    records = list(run(SUMMARIZATION, MESSAGES, Learner(), User()))
    assert records[1].writer == Usage(output_tokens=14)
    assert records[1].learning is None


def test_a_learn_that_fails_is_recorded_and_the_message_keeps_its_cost() -> None:
    @dataclass
    class Failing(Agent):
        def learn(self, message: Message, _before: str, _after: str) -> Usage:
            """Fail on the second message, with what the learn used."""
            if message.article == "Review 1.":
                raise LearningError("the pairs can't be recorded: No space", usage=Usage(1))
            return Usage()

    records = list(run(SUMMARIZATION, MESSAGES, Failing(), User()))
    assert records[1].learning == "the pairs can't be recorded: No space"
    assert (records[1].cost, records[1].error) == (2, None)
    assert records[1].writer == Usage(input_tokens=1, output_tokens=3)
    assert records[2].learning is None
    assert summarize(records).unlearned == 1


def test_a_model_failing_in_a_learn_is_recorded_the_same_way() -> None:
    @dataclass
    class Failing(Agent):
        def learn(self, _message: Message, _before: str, _after: str) -> Usage:
            """Fail as the gate's model would."""
            raise ModelRefusedError("refused", usage=Usage(output_tokens=2))

    records = list(run(SUMMARIZATION, MESSAGES, Failing(), User()))
    assert [record.learning for record in records] == ["refused", "refused", "refused"]
    assert records[0].error is None
    assert records[0].writer == Usage(output_tokens=5)


def test_learn_failures_in_a_row_stop_the_run_too() -> None:
    @dataclass
    class Failing(Agent):
        def learn(self, _message: Message, _before: str, _after: str) -> Usage:
            """Fail every learn."""
            raise LearningError("the pairs can't be recorded: No space")

    many = [
        Message(source="imdb", preference="question answering style", article=f"Review {n}.")
        for n in range(6)
    ]
    records = list(run(SUMMARIZATION, many, Failing(), User()))
    assert len(records) == 3
    assert all(record.learning is not None for record in records)
