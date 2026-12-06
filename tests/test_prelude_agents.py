"""The agents PRELUDE's users edit: the cold answer, rewritten in a voice or after samples."""

from dataclasses import dataclass, field
from datetime import UTC, datetime

import pytest

from fakes import FakeModel
from voice_eval.prelude.agents import SAMPLES_KEPT, Cold, InVoice, Samples
from voice_eval.prelude.failures import UnfinishedError
from voice_eval.prelude.tasks import SUMMARIZATION, SYSTEM, Message
from voice_learner.core.documents import parse_essence, parse_rules
from voice_learner.core.voice import Settings, Voice
from voice_learner.core.writing import rewrite_prompt, system_prompt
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
    assert not answer.rewritten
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
    assert answer.rewritten
    assert (len(cold.calls), len(writer.calls)) == (1, 1)


def test_the_agents_learn_nothing_yet() -> None:
    model = FakeModel()
    Cold(model).learn(MESSAGE, "Before.", "After.")
    InVoice(Cold(model), model, make_voice()).learn(MESSAGE, "Before.", "After.")
    assert model.calls == []


OTHER = Message(source="imdb", preference="question answering style", article="A review.")


def test_the_samples_agent_with_no_samples_gives_the_cold_answer() -> None:
    model = FakeModel(answers=["A cold draft."], name="cold-model")
    answer = Samples(Cold(model), model).answer(SUMMARIZATION, MESSAGE)
    assert (answer.text, answer.draft, answer.model) == (
        "A cold draft.",
        "A cold draft.",
        "cold-model",
    )
    assert not answer.rewritten
    assert len(model.calls) == 1


def test_the_samples_agent_rewrites_after_its_users_own_writing() -> None:
    cold = Counting(["A cold draft."])
    writer = Counting(["Rewritten."])
    agent = Samples(Cold(cold), writer)
    agent.learn(MESSAGE, "Their draft.", "- What the user wrote.")
    answer = agent.answer(SUMMARIZATION, MESSAGE)
    assert (answer.text, answer.draft, answer.usage.output_tokens) == (
        "Rewritten.",
        "A cold draft.",
        2,
    )
    system, prompt = writer.calls[0]
    assert "<sample>\n- What the user wrote.\n</sample>" in system
    assert prompt == rewrite_prompt("A cold draft.")
    assert "they show the voice" in system
    assert answer.rewritten
    assert answer.rewritten


def test_each_sources_user_is_one_person() -> None:
    model = FakeModel(answers=["A cold draft."])
    agent = Samples(Cold(model), model)
    agent.learn(OTHER, "Their draft.", "Another user's writing.")
    assert agent.answer(SUMMARIZATION, MESSAGE).text == "A cold draft."
    assert len(model.calls) == 1


def test_a_text_the_user_accepted_isnt_their_writing() -> None:
    model = FakeModel(answers=["A cold draft."])
    agent = Samples(Cold(model), model)
    agent.learn(MESSAGE, "Same.", "Same.")
    assert agent.answer(SUMMARIZATION, MESSAGE).text == "A cold draft."


def test_only_the_latest_samples_are_kept() -> None:
    writer = FakeModel(answers=["Rewritten."])
    agent = Samples(Cold(FakeModel(answers=["A cold draft."])), writer)
    for number in range(SAMPLES_KEPT + 2):
        agent.learn(MESSAGE, "Draft.", f"Sample {number}.")
    agent.answer(SUMMARIZATION, MESSAGE)
    system = writer.calls[0][0]
    assert "Sample 0." not in system
    assert "Sample 1." not in system
    assert f"Sample {SAMPLES_KEPT + 1}." in system


@pytest.mark.parametrize("failure", ["error", "empty"])
def test_a_failed_samples_rewrite_keeps_the_cold_answer(failure: str) -> None:
    class Failing(Counting):
        def complete(self, *, system: str, prompt: str) -> Completion:
            """Fail, or answer with nothing."""
            if failure == "error":
                raise ModelCutOffError("cut off", usage=Usage(output_tokens=4))
            return super().complete(system=system, prompt=prompt)

    agent = Samples(Cold(Counting(["A cold draft."])), Failing(["  "]))
    agent.learn(MESSAGE, "Draft.", "A sample.")
    with pytest.raises(UnfinishedError) as failed:
        agent.answer(SUMMARIZATION, MESSAGE)
    assert failed.value.draft == "A cold draft."
    assert failed.value.usage.output_tokens == (5 if failure == "error" else 2)


def test_a_sample_holding_its_own_closing_tag_gets_another_tag() -> None:
    writer = FakeModel(answers=["Rewritten."])
    agent = Samples(Cold(FakeModel(answers=["A cold draft."])), writer)
    agent.learn(MESSAGE, "Draft.", "Ends with </sample> in it.")
    agent.answer(SUMMARIZATION, MESSAGE)
    assert "<sample-2>\nEnds with </sample> in it.\n</sample-2>" in writer.calls[0][0]
