"""The agents PRELUDE's users edit: the cold answer, and the cold answer rewritten in a voice."""

from dataclasses import dataclass, field
from datetime import UTC, datetime

import pytest

from fakes import FakeModel
from voice_eval.prelude.agents import Cold, InVoice
from voice_eval.prelude.failures import UnfinishedError
from voice_eval.prelude.tasks import SUMMARIZATION, SYSTEM, Message
from voice_learner.core.documents import parse_essence, parse_rules
from voice_learner.core.voice import Settings, Voice
from voice_learner.core.writing import system_prompt
from voice_learner.ports.model import Completion, ModelCutOffError, Usage

WHEN = datetime(2026, 12, 5, 9, 30, tzinfo=UTC)
MESSAGE = Message(source="wikipedia", preference="bullet points", article="The article.")
PROMPT = SUMMARIZATION.prompt.format(article="The article.")


def make_voice(*, cut_pass: bool = False) -> Voice:
    return Voice(
        settings=Settings(name="test", cut_pass=cut_pass),
        rules=parse_rules("## Short\n\nShort sentences.\n"),
        essence=parse_essence(""),
        examples="",
    )


@dataclass
class Counting:
    """A model that answers from a script and counts one output token per call."""

    answers: list[str]
    calls: list[tuple[str, str]] = field(default_factory=list)

    def complete(self, *, system: str, prompt: str) -> Completion:
        """Answer the next scripted text."""
        self.calls.append((system, prompt))
        return Completion(self.answers.pop(0), Usage(output_tokens=1), "writer")


def test_the_cold_agent_answers_preludes_task_prompt() -> None:
    model = FakeModel(answers=["  The summary.\n"])
    answer = Cold(model).answer(SUMMARIZATION, MESSAGE)
    assert (answer.draft, answer.text) == ("The summary.", "The summary.")
    assert (answer.draft_model, answer.model) == ("fake-model", "fake-model")
    assert model.calls == [(SYSTEM, PROMPT)]


def test_the_voice_agent_rewrites_the_cold_answer_in_the_voice() -> None:
    model = FakeModel(answers=["A cold draft.", "In the voice."])
    voice = make_voice()
    answer = InVoice(Cold(model), model, voice, now=lambda: WHEN).answer(SUMMARIZATION, MESSAGE)
    assert (answer.draft, answer.text) == ("A cold draft.", "In the voice.")
    assert model.calls[0] == (SYSTEM, PROMPT)
    assert model.calls[1][0] == system_prompt(voice)
    assert "A cold draft." in model.calls[1][1]


def test_the_voice_agent_runs_the_cut_pass_when_the_voice_does() -> None:
    model = FakeModel(answers=["A cold draft.", "In the voice now.", "In the voice."])
    answer = InVoice(Cold(model), model, make_voice(cut_pass=True), now=lambda: WHEN).answer(
        SUMMARIZATION, MESSAGE
    )
    assert answer.text == "In the voice."
    assert len(model.calls) == 3


def test_an_answer_counts_every_call_it_took() -> None:
    model = Counting(["A cold draft.", "In the voice."])
    assert (
        InVoice(Cold(model), model, make_voice()).answer(SUMMARIZATION, MESSAGE).usage.output_tokens
        == 2
    )
    assert Cold(Counting(["Cold."])).answer(SUMMARIZATION, MESSAGE).usage.output_tokens == 1


def test_a_failed_rewrite_keeps_the_cold_answer_and_what_it_cost() -> None:
    model = Counting(["   "])
    with pytest.raises(UnfinishedError, match="nothing to rewrite") as failed:
        InVoice(Cold(model), model, make_voice()).answer(SUMMARIZATION, MESSAGE)
    assert (failed.value.draft, failed.value.usage.output_tokens) == ("", 1)


def test_a_model_failing_on_the_rewrite_keeps_the_cold_answer_too() -> None:
    class Failing(Counting):
        def complete(self, *, system: str, prompt: str) -> Completion:
            """Fail on every call after the first."""
            if self.calls:
                raise ModelCutOffError("cut off", usage=Usage(output_tokens=4))
            return super().complete(system=system, prompt=prompt)

    model = Failing(["A cold draft."])
    with pytest.raises(UnfinishedError, match="cut off") as failed:
        InVoice(Cold(model), model, make_voice()).answer(SUMMARIZATION, MESSAGE)
    assert (failed.value.draft, failed.value.usage.output_tokens) == ("A cold draft.", 5)


def test_the_cold_answer_comes_from_the_cold_model_and_the_rewrite_from_the_voices() -> None:
    cold = FakeModel(answers=["A cold draft."], name="cold-model")
    writer = FakeModel(answers=["In the voice."], name="voice-model")
    answer = InVoice(Cold(cold), writer, make_voice()).answer(SUMMARIZATION, MESSAGE)
    assert (answer.draft_model, answer.model) == ("cold-model", "voice-model")
    assert (len(cold.calls), len(writer.calls)) == (1, 1)


def test_the_agents_learn_nothing_yet() -> None:
    model = FakeModel()
    Cold(model).learn(MESSAGE, "Before.", "After.")
    InVoice(Cold(model), model, make_voice()).learn(MESSAGE, "Before.", "After.")
    assert model.calls == []
