"""The past-edits eval: each held-out edit scored cold, in the learned voice and after samples."""

import json
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta

from fakes import FakeModel, FakeVoiceStore, voice_of
from voice_eval.past_edits.harness import Built, Trial, build, describe, summarize, trials
from voice_eval.prelude.agents import SAMPLES_KEPT
from voice_learner.core.pairs import Channel, Context, Pair
from voice_learner.core.voice import Settings
from voice_learner.core.writing import rewrite_prompt, system_prompt
from voice_learner.ports.model import Completion, ModelRefusedError, Usage

WHEN = datetime(2026, 10, 1, 9, 0, tzinfo=UTC)
BANNED = '## 1. Plain\n\n```voice\n[[banned]]\nword = "leverage"\n```\n'


def pair(before: str, after: str, minutes: int = 0, section: str | None = None) -> Pair:
    context = {"section": section} if section else {}
    return Pair(
        before, after, Channel.FILE_EDIT, WHEN + timedelta(minutes=minutes), Context(context)
    )


def habit(count: int = 3) -> list[Pair]:
    return [pair(f"We utilize {n}.", f"We use {n}.", n) for n in range(count)]


@dataclass
class Echo:
    """A model that rewrites a text as it was, under samples, and fixes "utilize" under rules.

    Each call bills one token out.
    """

    calls: list[tuple[str, str]] = field(default_factory=list)
    name: str = "echo"

    def complete(self, *, system: str, prompt: str) -> Completion:
        """Answer the rewrite or the fix, at one token out."""
        self.calls.append((system, prompt))
        text = prompt.split("<text>\n", 1)[1].split("\n</text>", 1)[0]
        fixed = text.replace("utilize", "use") if "<rules>" in system else text
        return Completion(fixed, Usage(output_tokens=1), self.name)


def test_building_learns_the_pairs_oldest_first_and_consolidates_once() -> None:
    store = FakeVoiceStore(voice=voice_of(BANNED, settings=Settings(name="mine", replays=0)))
    pairs = list(reversed(habit()))
    built = build(store, pairs, model=None, now=WHEN + timedelta(days=1))
    assert [p.recorded_at for p in store.pairs.items] == [p.recorded_at for p in habit()]
    assert store.pairs.items[0].context == Context({})
    assert built.learned == 3
    assert built.graduated == ("utilize",)
    assert (built.vetoed, built.candidates) == ((), 0)
    assert "utilize" in store.voice.rules.source


def test_building_runs_the_gate_with_the_model_and_counts_what_it_used() -> None:
    store = FakeVoiceStore(voice=voice_of(BANNED, settings=Settings(name="mine", inferences=0)))
    model = Echo()
    built = build(store, habit(), model=model, now=WHEN + timedelta(days=1))
    assert built.graduated == ("utilize",)
    assert built.usage.output_tokens == len(model.calls) > 0
    assert built.problems == ()


def test_building_keeps_the_pairs_own_context_and_time() -> None:
    store = FakeVoiceStore(voice=voice_of(BANNED, settings=Settings(name="mine", replays=0)))
    build(store, [pair("We utilize a.", "We use a.", 5, "Fewer Words")], None, now=WHEN)
    (kept,) = store.pairs.items
    assert (kept.context["section"], kept.recorded_at) == (
        "Fewer Words",
        WHEN + timedelta(minutes=5),
    )


def test_a_pair_the_voice_holds_already_isnt_counted_as_learned() -> None:
    store = FakeVoiceStore(voice=voice_of(BANNED, settings=Settings(name="mine", replays=0)))
    same = pair("We utilize a.", "We use a.")
    built = build(store, [same, same], None, now=WHEN)
    assert built.learned == 1


def test_a_consolidation_that_fails_is_a_problem_not_a_crash() -> None:
    store = FakeVoiceStore(voice=voice_of(BANNED, settings=Settings(name="mine", inferences=0)))

    class Refusing(Echo):
        def complete(self, **_request: str) -> Completion:
            """Refuse every call."""
            raise ModelRefusedError("refused", usage=Usage(output_tokens=2))

    built = build(store, habit(), model=Refusing(), now=WHEN + timedelta(days=1))
    assert built.learned == 3
    assert built.graduated == ()
    assert len(built.problems) == 1
    assert "refused" in built.problems[0]
    assert built.usage.output_tokens == 2


def test_each_held_out_pair_is_scored_three_ways() -> None:
    voice = voice_of(BANNED, settings=Settings(name="mine", cut_pass=False))
    model = Echo()
    held = [
        pair("We utilize it and leverage that.", "We use it and leverage that.", section="Plain")
    ]
    (trial,) = list(
        trials(held, voice=voice, model=model, samples=["We use things."], now=lambda: WHEN)
    )
    assert (trial.index, trial.pair, trial.section) == (0, held[0].id, "Plain")
    assert trial.cold == 1
    assert (trial.voice, trial.voice_cost, trial.voice_model) == (
        "We use it and leverage that.",
        0,
        "echo",
    )
    assert (trial.samples, trial.samples_cost) == ("We utilize it and leverage that.", 1)
    assert trial.writer.output_tokens == len(model.calls)
    assert (trial.voice_error, trial.samples_error) == (None, None)
    system, prompt = model.calls[0]
    assert system == system_prompt(voice)
    assert prompt == rewrite_prompt(held[0].before)
    system, prompt = model.calls[-1]
    assert "<sample>\nWe use things.\n</sample>" in system
    assert prompt == rewrite_prompt(held[0].before)


def test_the_voice_rewrite_runs_the_cut_pass_when_the_voice_does() -> None:
    model = FakeModel(answers=["Rewritten now.", "Rewritten.", "After samples."])
    (trial,) = list(
        trials(
            [pair("Before.", "After.")],
            voice=voice_of(BANNED),
            model=model,
            samples=["S."],
            now=lambda: WHEN,
        )
    )
    assert (trial.voice, trial.samples) == ("Rewritten.", "After samples.")
    assert len(model.calls) == 3


def test_a_failed_rewrite_is_recorded_on_its_arm_and_the_other_arm_still_runs() -> None:
    class Failing(Echo):
        def complete(self, *, system: str, prompt: str) -> Completion:
            """Refuse the voice's rewrite; answer the samples'."""
            if "<sample>" not in system:
                raise ModelRefusedError("refused", usage=Usage(output_tokens=3))
            return super().complete(system=system, prompt=prompt)

    voice = voice_of(BANNED, settings=Settings(name="mine", cut_pass=False))
    (trial,) = list(
        trials([pair("B.", "A.")], voice=voice, model=Failing(), samples=["S."], now=lambda: WHEN)
    )
    assert (trial.voice, trial.voice_cost, trial.voice_error) == (None, None, "refused")
    assert (trial.samples, trial.samples_cost) == ("B.", 1)
    assert trial.writer.output_tokens == 4


def test_an_empty_samples_rewrite_fails_that_arm() -> None:
    model = FakeModel(answers=["Rewritten.", "   "])
    voice = voice_of(BANNED, settings=Settings(name="mine", cut_pass=False))
    (trial,) = list(
        trials([pair("B.", "A.")], voice=voice, model=model, samples=["S."], now=lambda: WHEN)
    )
    assert trial.samples_error == "the rewrite came back empty"
    assert trial.voice == "Rewritten."


def test_three_pairs_failing_in_a_row_stop_the_trials() -> None:
    class Refusing(Echo):
        def complete(self, **_request: str) -> Completion:
            """Refuse every call."""
            raise ModelRefusedError("refused", usage=Usage())

    held = [pair(f"B{n}.", "A.") for n in range(5)]
    done = list(
        trials(held, voice=voice_of(BANNED), model=Refusing(), samples=[], now=lambda: WHEN)
    )
    assert len(done) == 3


def test_a_trial_is_one_line_of_json() -> None:
    trial = Trial(0, "abc", None, "B.", "A.", 1, writer=Usage(output_tokens=2))
    record = json.loads(trial.to_json())
    assert record["pair"] == "abc"
    assert record["writer"]["output_tokens"] == 2
    assert record["voice_error"] is None
    assert "\n" not in trial.to_json()


def test_a_summary_averages_each_arm_over_the_pairs_every_arm_finished() -> None:
    done = [
        Trial(0, "a", None, "B.", "A.", 4, voice="V", voice_cost=2, samples="S", samples_cost=3),
        Trial(1, "b", None, "B.", "A.", 2, voice="V", voice_cost=0, samples="S", samples_cost=1),
        Trial(2, "c", None, "B.", "A.", 9, voice_error="refused", samples="S", samples_cost=0),
    ]
    summary = summarize(done)
    assert (summary.pairs, summary.scored, summary.failed) == (3, 2, 1)
    assert (summary.cold, summary.voice, summary.samples) == (3.0, 1.0, 2.0)
    assert "3 held-out pairs, 2 scored every way, 1 failed" in describe(summary)
    assert "cold 3.0, in the voice 1.0, after samples 2.0" in describe(summary)


def test_a_summary_of_nothing_scored_has_no_means() -> None:
    summary = summarize([Trial(0, "a", None, "B.", "A.", 4, voice_error="x", samples_error="y")])
    assert (summary.cold, summary.voice, summary.samples) == (None, None, None)
    assert "no mean cost" in describe(summary)


def test_the_samples_are_the_latest_training_afters() -> None:
    from voice_eval.past_edits.harness import latest_samples

    pairs = [pair(f"B{n}.", f"A{n}.", minutes=n) for n in range(SAMPLES_KEPT + 2)]
    assert latest_samples(reversed(pairs)) == [f"A{n}." for n in range(2, SAMPLES_KEPT + 2)]


def test_a_built_voice_describes_itself() -> None:
    built = Built(
        learned=92, graduated=("utilize",), vetoed=("leverage",), candidates=1, usage=Usage()
    )
    assert describe(built) == (
        "92 pairs learned, 0 waiting on a question; graduated: utilize; vetoed: leverage; "
        "1 candidate left"
    )


def test_a_pair_set_aside_behind_a_question_is_counted_as_waiting() -> None:
    store = FakeVoiceStore(voice=voice_of(BANNED, settings=Settings(name="mine", replays=0)))
    pairs = [pair("We use it.", "We leverage it.", 1), pair("We utilize a.", "We use a.", 2)]
    built = build(store, pairs, None, now=WHEN + timedelta(days=1))
    assert (built.learned, built.questioned) == (2, 1)
    assert "2 pairs learned, 1 waiting on a question" in describe(built)


class Reading(Echo):
    """An `Echo` that finds one preference in whatever edits it's shown; `down` refuses them."""

    down: bool = False

    def complete(self, *, system: str, prompt: str) -> Completion:
        """Name the preference, or refuse, when asked what the edits show."""
        if '"preferences"' not in prompt:
            return super().complete(system=system, prompt=prompt)
        self.calls.append((system, prompt))
        if self.down:
            raise ModelRefusedError("declined")
        found = {"recorded": "P1"} if "P1. Short" in prompt else {"title": "Short", "rule": "Cut."}
        text = json.dumps({"preferences": [{**found, "edits": [1]}]})
        return Completion(text, Usage(output_tokens=1), self.name)


def inferring(inferences: int) -> FakeVoiceStore:
    settings = Settings(
        name="mine", inferences=inferences, replays=0, judgments=0, count_swaps=False
    )
    return FakeVoiceStore(voice=voice_of("", settings=settings))


def test_a_voice_that_infers_has_its_edits_read_before_it_consolidates() -> None:
    built = build(inferring(3), habit(), model=Reading(), now=WHEN + timedelta(days=1))
    assert (built.graduated, built.usage.output_tokens, built.problems) == (("Short",), 3, ())
    assert built.uncounted == ()


def test_the_build_makes_no_more_reading_calls_than_the_voice_allows() -> None:
    model = Reading()
    build(inferring(2), habit(5), model=model, now=WHEN + timedelta(days=1))
    assert len(model.calls) == 2


def test_what_went_wrong_in_the_reading_isnt_a_candidate_skipped() -> None:
    model = Reading()
    model.down = True
    built = build(inferring(1), habit(), model=model, now=WHEN + timedelta(days=1))
    assert built.problems == ()
    assert "declined" in built.uncounted[0]


def test_a_preference_thats_ready_is_among_the_candidates_left() -> None:
    store = inferring(3)
    store.voice = replace(store.voice, settings=replace(store.voice.settings, replays=1))

    class Failing(Reading):
        def complete(self, *, system: str, prompt: str) -> Completion:
            """Read the edits, and fail the gate."""
            if '"preferences"' not in prompt:
                raise ModelRefusedError("declined")
            return super().complete(system=system, prompt=prompt)

    built = build(store, habit(), model=Failing(), now=WHEN + timedelta(days=1))
    assert (built.graduated, built.candidates) == ((), 1)
    assert built.problems[0].startswith("Short: ")
