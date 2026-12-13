"""The agents PRELUDE's users edit: the cold answer, rewritten in a voice or after samples."""

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta

import pytest

from fakes import FakeModel, FakeVoiceStore, MemoryLog, voice_of
from voice_eval.prelude.agents import LEARNING, SAMPLES_KEPT, Cold, InVoice, Learning, Samples
from voice_eval.prelude.failures import UnfinishedError
from voice_eval.prelude.tasks import SUMMARIZATION, SYSTEM, Message
from voice_learner.core.documents import VoiceFormatError, parse_essence, parse_rules
from voice_learner.core.learning import LearningError
from voice_learner.core.pairs import Pair
from voice_learner.core.voice import Settings, Voice
from voice_learner.core.writing import rewrite_prompt, system_prompt
from voice_learner.ports.model import Completion, ModelCutOffError, ModelRefusedError, Usage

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


def test_the_learning_agents_settings_are_the_owners() -> None:
    assert (LEARNING.graduate_after, LEARNING.graduation, LEARNING.judgments) == (
        2,
        "automatic",
        0,
    )
    assert LEARNING.replays > 0
    assert LEARNING.ask_broken_rules is False


def ticking() -> Callable[[], datetime]:
    """A clock a minute on at each call: the learner tells learns apart by their time."""
    minutes = itertools.count()
    return lambda: WHEN + timedelta(minutes=next(minutes))


def stores(
    *, cut_pass: bool = False
) -> tuple[dict[str, FakeVoiceStore], Callable[[str], FakeVoiceStore]]:
    """Empty voices with the learning agent's settings, one per user, as they're asked for.

    The cut pass is off unless asked, which keeps the replay gate, the cut pass's, out of a test.
    """
    made: dict[str, FakeVoiceStore] = {}

    def store_for(user: str) -> FakeVoiceStore:
        if user not in made:
            made[user] = FakeVoiceStore(
                voice=voice_of(settings=replace(LEARNING, name=user, cut_pass=cut_pass))
            )
        return made[user]

    return made, store_for


def test_the_learning_agent_answers_cold_until_the_voice_holds_something() -> None:
    model = FakeModel(answers=["A cold draft."], name="cold-model")
    made, store_for = stores()
    answer = Learning(Cold(model), model, store_for).answer(SUMMARIZATION, MESSAGE)
    assert (answer.text, answer.rewritten, answer.model) == ("A cold draft.", False, "cold-model")
    assert len(model.calls) == 1
    assert sorted(made) == ["wikipedia"]


def test_the_learning_agent_learns_each_edit_into_the_users_voice() -> None:
    made, store_for = stores()
    agent = Learning(Cold(FakeModel()), FakeModel(), store_for, now=lambda: WHEN)
    usage = agent.learn(MESSAGE, "We utilize it.", "We use it.")
    assert usage == Usage()
    (pair,) = made["wikipedia"].pairs.items
    assert (pair.before, pair.after) == ("We utilize it.", "We use it.")
    assert pair.context["source"] == "wikipedia"
    assert pair.recorded_at == WHEN


def test_an_edit_that_writes_back_what_the_voice_banned_asks_nothing_and_counts() -> None:
    made, store_for = stores()
    agent = Learning(Cold(FakeModel()), FakeModel(), store_for, now=ticking())
    for number in range(LEARNING.graduate_after):
        agent.learn(MESSAGE, f"We utilize {number}.", f"We use {number}.")
    store = made["wikipedia"]
    (rule,) = store.voice.rules.sections
    assert rule.data.banned[0].words == ("utilize",)
    agent.learn(MESSAGE, "We use it.", "We utilize it.")
    assert store.questions.items == []
    assert store.voice.rules.section(rule.title).data.evidence.against == 1


def test_a_banned_word_put_back_again_and_again_gets_its_alternative_no_ban() -> None:
    made, store_for = stores()
    agent = Learning(Cold(FakeModel()), FakeModel(), store_for, now=ticking())
    for number in range(LEARNING.graduate_after):
        agent.learn(MESSAGE, f"We utilize {number}.", f"We use {number}.")
    for number in range(6):
        agent.learn(MESSAGE, f"They use {number} now.", f"They utilize {number} now.")
    banned = [
        entry.words for s in made["wikipedia"].voice.rules.sections for entry in s.data.banned
    ]
    assert banned == [("utilize",)]


def test_an_edit_that_changed_nothing_teaches_nothing() -> None:
    made, store_for = stores()
    Learning(Cold(FakeModel()), FakeModel(), store_for).learn(MESSAGE, "Same.", "Same.")
    assert made == {}


def test_each_user_has_a_voice_of_their_own() -> None:
    made, store_for = stores()
    agent = Learning(Cold(FakeModel()), FakeModel(), store_for)
    agent.learn(MESSAGE, "We utilize it.", "We use it.")
    agent.learn(replace(MESSAGE, source="cnn"), "We utilize that.", "We use that.")
    assert sorted(made) == ["cnn", "wikipedia"]
    assert len(made["cnn"].pairs.items) == 1


def test_what_the_voice_learns_rewrites_the_next_answer() -> None:
    writer = FakeModel(answers=["A cold draft.", "In the voice."])
    made, store_for = stores()
    agent = Learning(Cold(writer), writer, store_for, now=ticking())
    for number in range(LEARNING.graduate_after):
        agent.learn(MESSAGE, f"We utilize {number}.", f"We use {number}.")
    assert "utilize" in made["wikipedia"].voice.rules.source
    answer = agent.answer(SUMMARIZATION, MESSAGE)
    assert (answer.text, answer.rewritten) == ("In the voice.", True)
    assert writer.calls[1][0] == system_prompt(made["wikipedia"].voice)


def test_the_learnings_usage_is_the_agents() -> None:
    _, store_for = stores(cut_pass=True)
    model = Counting(["Whatever."] * 20)
    agent = Learning(Cold(model), model, store_for, now=ticking())
    for number in range(LEARNING.graduate_after):
        usage = agent.learn(MESSAGE, f"We utilize {number}.", f"We use {number}.")
    assert usage.output_tokens > 0
    assert usage.output_tokens == len(model.calls)


def test_a_learn_that_fails_raises_its_error() -> None:
    class Full(MemoryLog[Pair]):
        def append(self, _items: object) -> int:
            """Fail as a full disk would."""
            raise OSError(28, "No space left on device", "pairs.jsonl")

    _, store_for = stores()
    agent = Learning(Cold(FakeModel()), FakeModel(), store_for)
    store_for("wikipedia").pairs = Full()
    with pytest.raises(LearningError, match="No space left"):
        agent.learn(MESSAGE, "We utilize it.", "We use it.")


def test_a_voice_that_cant_be_read_fails_the_answer_and_keeps_the_cold_draft() -> None:
    class Unreadable(FakeVoiceStore):
        def load(self) -> Voice:
            """Fail as a broken file would."""
            raise VoiceFormatError("voice.toml: not valid TOML")

    model = Counting(["A cold draft."])
    agent = Learning(Cold(model), model, lambda _user: Unreadable())
    with pytest.raises(UnfinishedError, match="not valid TOML") as failed:
        agent.answer(SUMMARIZATION, MESSAGE)
    assert (failed.value.draft, failed.value.usage.output_tokens) == ("A cold draft.", 1)


def test_the_other_agents_learn_for_nothing() -> None:
    model = FakeModel()
    assert Cold(model).learn(MESSAGE, "Before.", "After.") == Usage()
    assert InVoice(Cold(model), model, make_voice()).learn(MESSAGE, "B.", "A.") == Usage()
    assert Samples(Cold(model), model).learn(MESSAGE, "B.", "A.") == Usage()


def refusing() -> FakeModel:
    def refuse(_system: str, _prompt: str) -> str:
        raise ModelRefusedError("refused", usage=Usage(output_tokens=2))

    return FakeModel(answers=refuse)


def test_a_gate_whose_model_fails_fails_the_learn_with_what_it_used() -> None:
    _, store_for = stores(cut_pass=True)
    agent = Learning(Cold(FakeModel()), refusing(), store_for, now=ticking())
    agent.learn(MESSAGE, "We utilize 0.", "We use 0.")
    with pytest.raises(LearningError, match="replay gate's model failed: refused") as failed:
        agent.learn(MESSAGE, "We utilize 1.", "We use 1.")
    assert failed.value.usage == Usage(output_tokens=2)


def test_a_consolidation_that_fails_fails_the_learn() -> None:
    made, store_for = stores()
    agent = Learning(Cold(FakeModel()), FakeModel(), store_for, now=ticking())
    agent.learn(MESSAGE, "We utilize 0.", "We use 0.")
    made["wikipedia"].fail_save = PermissionError(13, "Permission denied", "WritingStyle.md")
    with pytest.raises(LearningError, match="Permission denied"):
        agent.learn(MESSAGE, "We utilize 1.", "We use 1.")
    assert len(made["wikipedia"].pairs.items) == 2


def test_a_candidate_skipped_for_another_reason_isnt_a_failure() -> None:
    made, store_for = stores()
    agent = Learning(Cold(FakeModel()), FakeModel(), store_for, now=ticking())
    made["wikipedia"] = FakeVoiceStore(
        voice=Voice(
            replace(LEARNING, name="wikipedia", cut_pass=False),
            parse_rules('## 1. Plain\n\n```voice\n[[banned]]\npattern = "utilize"\n```\n'),
            parse_essence(""),
            "",
        )
    )
    for number in range(LEARNING.graduate_after):
        assert agent.learn(MESSAGE, f"We utilize {number}.", f"We use {number}.") == Usage()


def test_a_voice_that_cant_be_made_fails_the_answer_and_the_learn() -> None:
    def no_room(_user: str) -> FakeVoiceStore:
        raise PermissionError(13, "Permission denied", "voices/wikipedia")

    model = Counting(["A cold draft."])
    agent = Learning(Cold(model), model, no_room)
    with pytest.raises(UnfinishedError, match="Permission denied") as failed:
        agent.answer(SUMMARIZATION, MESSAGE)
    assert failed.value.draft == "A cold draft."
    with pytest.raises(LearningError, match=r"can't be made.*Permission denied"):
        agent.learn(MESSAGE, "B.", "A.")
