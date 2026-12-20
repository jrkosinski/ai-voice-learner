"""Learning from edits given no reason: the preferences they show, counted and made rules."""

import json
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from fakes import FakeVoiceStore, MemoryLog, verdicts, voice_of
from voice_learner.core.documents import ReadOnlyError, VoiceFormatError
from voice_learner.core.graduation import Graduation, Outcome
from voice_learner.core.learning import (
    LearningError,
    answer_question,
    consolidate,
    learn_from_texts,
    preferences_on_record,
    recount,
)
from voice_learner.core.pairs import Reason
from voice_learner.core.preferences import Inference, PreferenceFormatError
from voice_learner.core.voice import Settings
from voice_learner.ports.model import Completion, ModelUnavailableError, Usage

WHEN = datetime(2026, 12, 20, 9, 30, tzinfo=UTC)
LEAD = "Lead With the Point"
RULE = "Put the conclusion in the first sentence."
BANNED = '## Banned\n\n```voice\n[[banned]]\nword = "leverage"\n```\n'


@dataclass
class Reader:
    """A model that finds one preference in every edit, and rewrites a text as `fix` leaves it.

    It names the preference by number once it's on record. Every call bills one token out.
    """

    fix: str = "We wait because of the rain in the north."
    against: bool = False
    contradicts: str | None = None
    calls: list[str] = field(default_factory=list)

    @property
    def read(self) -> int:
        """How many calls asked what edits show."""
        return sum('"preferences"' in prompt for prompt in self.calls)

    def complete(self, *, system: str, prompt: str) -> Completion:  # noqa: ARG002
        """Answer whichever question was asked."""
        self.calls.append(prompt)
        return Completion(self._answer(prompt), Usage(output_tokens=1), "reader")

    def _answer(self, prompt: str) -> str:
        if "with these titles:" in prompt:
            return verdicts(prompt)
        if '"contradicts"' in prompt:
            return json.dumps({"contradicts": self.contradicts})
        if '"preferences"' not in prompt:
            text = prompt.split("<text>\n", 1)[1].split("\n</text>", 1)[0]
            return self.fix if RULE in prompt else text
        known = f"P1. {LEAD}" in prompt
        said: dict[str, Any] = {"recorded": "P1"} if known else {"title": LEAD, "rule": RULE}
        return json.dumps({"preferences": [{**said, "edits": [1], "against": self.against}]})


def store_with(rules: str = "", **settings: Any) -> FakeVoiceStore:
    return FakeVoiceStore(voice=voice_of(rules, settings=Settings(name="mine", **settings)))


def learn(store: FakeVoiceStore, day: int, model: Any = None, **given: Any) -> Any:
    """One learn: an edit that leads with the point, about something new each time."""
    return learn_from_texts(
        f"Because of the rain in the north {day}, we wait.\n",
        f"We wait because of the rain in the north {day}.\n",
        store=store,
        now=WHEN + timedelta(days=day),
        model=model,
        **given,
    )


# Reading.


def test_a_learn_with_no_reason_reports_the_preference_its_edits_show() -> None:
    store, model = store_with(), Reader()
    learned = learn(store, 0, model)
    (found,) = learned.inferred
    assert (found.title, found.rule, found.shown) == (LEAD, RULE, 1)
    assert (learned.preferences, learned.unread) == ((), 0)
    assert learned.usage == Usage(output_tokens=1)
    assert len(store.preferences.items) == 1
    assert store.saved == []


def test_a_preference_shown_again_is_counted_and_ready_at_the_threshold() -> None:
    store, model = store_with(), Reader()
    counts = [learn(store, day, model) for day in range(3)]
    assert [learned.inferred[0].shown for learned in counts] == [1, 2, 3]
    assert [len(learned.preferences) for learned in counts] == [0, 0, 1]
    assert store.voice.rules.sections == ()


def test_an_edit_read_once_isnt_asked_about_again() -> None:
    store, model = store_with(), Reader()
    learn(store, 0, model)
    counted = recount(store, now=WHEN, model=model)
    assert (model.read, counted.inferred) == (1, ())


@pytest.mark.parametrize("reason", [Reason(text="too long"), Reason(tags=frozenset({"fact"}))])
def test_an_edit_given_a_reason_isnt_read_for_a_preference(reason: Reason) -> None:
    store, model = store_with(read_reasons=False), Reader()
    learned = learn(store, 0, model, reason=reason)
    assert (model.read, learned.unread) == (0, 0)


def test_an_edit_a_question_was_asked_about_isnt_read_before_or_after_the_answer() -> None:
    store, model = store_with(BANNED, read_reasons=False), Reader()
    learned = learn_from_texts(
        "We use it.\n", "We leverage it.\n", store=store, now=WHEN, model=model
    )
    tone = Reason(tags=frozenset({"tone"}))
    answered = answer_question(learned.questions[0].id, tone, store=store, now=WHEN, model=model)
    assert (model.read, learned.unread, answered.unread) == (0, 0, 0)


def test_without_a_model_the_edits_wait_for_one() -> None:
    store, model = store_with(), Reader()
    assert learn(store, 0).unread == 1
    learned = learn(store, 1, model)
    assert (learned.inferred[0].shown, learned.unread, model.read) == (2, 0, 2)


def test_the_cap_is_calls_a_recount_the_newest_learn_first() -> None:
    store, model = store_with(inferences=1), Reader()
    learn(store, 0)
    learned = learn(store, 1, model)
    assert (model.read, learned.unread) == (1, 1)
    assert "north 1" in model.calls[0]


def test_inferences_at_zero_switches_it_off_asking_and_counting_and_graduating_alike() -> None:
    store, model = store_with(), Reader()
    for day in range(3):
        learn(store, day, model)
    store.voice = replace(store.voice, settings=Settings(name="mine", inferences=0))
    learned = learn(store, 3, model)
    assert (learned.inferred, learned.preferences, learned.unread, model.read) == ((), (), 0, 3)
    assert consolidate(store, now=WHEN, model=model).graduated == ()
    assert preferences_on_record(store) == []


def test_a_model_thats_down_leaves_the_learn_done_and_the_edits_waiting() -> None:
    class Down(Reader):
        def complete(self, *, system: str, prompt: str) -> Completion:  # noqa: ARG002
            raise ModelUnavailableError("down")

    store = store_with()
    learned = learn(store, 0, Down())
    assert (learned.added, learned.unread) == (1, 1)
    assert "what the edits show" in (learned.uncounted or "")


def test_a_record_that_cant_be_read_stops_the_asking_and_leaves_the_rest_counted() -> None:
    class Damaged(MemoryLog[Inference]):
        def read(self) -> list[Inference]:
            raise PreferenceFormatError("preferences.jsonl, line 1: not valid JSON")

    store, model = store_with(), Reader()
    store.preferences = Damaged()
    learned = learn(store, 0, model)
    assert (learned.added, model.read) == (1, 0)
    assert "preferences can't be read" in (learned.uncounted or "")
    done = consolidate(store, now=WHEN, model=model)
    assert "preferences can't be read" in (done.uncounted or "")
    with pytest.raises(LearningError, match="preferences can't be read"):
        preferences_on_record(store)


def test_what_cant_be_kept_counts_this_once_and_is_said() -> None:
    class Full(MemoryLog[Inference]):
        def append(self, items: Any) -> int:  # noqa: ARG002
            raise OSError(28, "No space left on device", "preferences.jsonl")

    store = store_with()
    store.preferences = Full()
    learned = learn(store, 0, Reader())
    assert learned.inferred[0].shown == 1
    assert "No space left" in (learned.uncounted or "")


# Graduating.


def ready(rules: str = "", **settings: Any) -> FakeVoiceStore:
    """A voice three learns have shown the preference to."""
    store = store_with(rules, **settings)
    for day in range(3):
        learn(store, day, Reader())
    return store


def test_consolidate_makes_a_preference_shown_often_enough_a_rule() -> None:
    store, model = ready(), Reader()
    done = consolidate(store, now=WHEN, model=model)
    (graduate,) = done.graduated
    assert (graduate.phrase, graduate.rule, graduate.taken_out) == (LEAD, LEAD, 3)
    assert graduate.preference
    assert graduate.distances is not None
    assert graduate.distances[0] < graduate.distances[1]
    assert RULE in store.voice.rules.section(LEAD).text
    assert store.graduations.items == [graduate]
    assert (done.preferences, done.pinned) == ((), ())
    # Two calls for each edit replayed, and one to judge each edit against the rule it made.
    assert done.usage.output_tokens == 3 * 2 + 3
    assert recount(store, now=WHEN).pinned == ()


def test_the_gate_vetoes_a_preference_and_holds_it_back() -> None:
    store, model = ready(), Reader(fix="Nothing like what the person wrote, at any length at all.")
    done = consolidate(store, now=WHEN, model=model)
    assert ([g.phrase for g in done.vetoed], done.graduated, store.saved) == ([LEAD], (), [])
    assert consolidate(store, now=WHEN, model=model).vetoed == ()
    for day in range(3, 6):
        learned = learn(store, day, model)
    assert [p.title for p in learned.preferences] == [LEAD]


def test_with_no_model_a_preference_waits_unless_the_gate_is_off() -> None:
    store = ready()
    assert consolidate(store, now=WHEN).skipped == ((LEAD, "no model to run the replay gate"),)
    off = ready(replays=0)
    (graduate,) = consolidate(off, now=WHEN).graduated
    assert graduate.distances is None


def test_a_prose_rule_is_gated_with_the_cut_pass_off_too() -> None:
    store, model = ready(cut_pass=False), Reader(fix="Nothing like it, at any length, at all.")
    assert len(consolidate(store, now=WHEN, model=model).vetoed) == 1


def test_a_gate_whose_model_fails_skips_the_preference_and_keeps_its_usage() -> None:
    class Failing(Reader):
        def complete(self, *, system: str, prompt: str) -> Completion:
            if RULE in prompt:
                raise ModelUnavailableError("down", usage=Usage(output_tokens=5))
            return super().complete(system=system, prompt=prompt)

    done = consolidate(ready(), now=WHEN, model=Failing())
    assert "the replay gate's model failed: down" in dict(done.skipped)[LEAD]
    assert done.usage.output_tokens == 6


def test_a_title_that_wouldnt_read_back_is_skipped_and_said() -> None:
    store = ready()
    store.voice = replace(store.voice, rules=voice_of("## One\n\n```\nopen\n").rules)
    store.written["rules"] = store.voice.rules.source
    done = consolidate(store, now=WHEN, model=Reader())
    assert "code block" in dict(done.skipped)[LEAD]


def test_a_rule_the_person_takes_out_is_recorded_and_stays_out() -> None:
    store, model = ready(), Reader()
    consolidate(store, now=WHEN, model=model)
    store.voice = replace(store.voice, rules=voice_of().rules)
    learned = learn(store, 3, model)
    (gone,) = learned.removed
    assert (gone.outcome, gone.phrase, gone.taken_out) == (Outcome.REMOVED, LEAD, 4)
    assert learned.preferences == ()
    assert consolidate(store, now=WHEN, model=model).graduated == ()


def test_with_graduation_automatic_the_third_learn_writes_the_rule() -> None:
    store, model = store_with(graduation="automatic"), Reader()
    learned = [learn(store, day, model) for day in range(3)]
    last = learned[-1].consolidated
    assert last is not None
    assert [g.phrase for g in last.graduated] == [LEAD]
    assert (learned[-1].inferred[0].shown, learned[-1].preferences) == (3, ())
    # The edits read, the gate's replays, and the edits judged against the new rule.
    assert learned[-1].usage.output_tokens == 1 + 3 * 2 + 3


def test_the_cap_holds_for_a_learn_that_consolidates_too() -> None:
    store, model = store_with(graduation="automatic", inferences=1), Reader()
    learn(store, 0)
    learned = learn(store, 1, model)
    assert [(p.title, p.shown) for p in learned.inferred] == [(LEAD, 1)]
    assert (model.read, learned.unread) == (1, 1)


def test_a_consolidation_reads_no_edits() -> None:
    store, model = store_with(), Reader()
    learn(store, 0)
    done = consolidate(store, now=WHEN, model=model)
    assert (model.read, done.unread) == (0, 1)


def test_a_preference_that_contradicts_a_rule_is_held_back_and_the_rule_named() -> None:
    rules = "## Context First\n\nGive the reason before the conclusion.\n"
    store = ready(rules=rules, judgments=0)
    done = consolidate(store, now=WHEN, model=Reader(contradicts="Context First"))
    (vetoed,) = done.vetoed
    assert (vetoed.phrase, vetoed.conflict, done.graduated) == (LEAD, "Context First", ())
    assert store.voice.rules.source == rules
    assert done.usage.output_tokens == 1
    assert consolidate(store, now=WHEN, model=Reader()).graduated == ()


def test_read_only_rules_are_refused_before_the_gate_is_paid_for() -> None:
    store, model = ready(), Reader()
    store.fail_save = ReadOnlyError("WritingStyle.md is read-only")
    with pytest.raises(LearningError, match="read-only; no graduation was recorded"):
        consolidate(store, now=WHEN, model=model)
    assert model.calls == []


def test_a_veto_is_kept_when_the_rules_it_came_with_cant_be_saved() -> None:
    class Splitting(Reader):
        def _answer(self, prompt: str) -> str:
            """Hold a text to the odd rule by breaking it."""
            if "Be odd." in prompt and '"contradicts"' not in prompt:
                return "Nothing like it, at any length, at all."
            return super()._answer(prompt)

    store = ready()
    odd = [
        replace(
            one, showings=(*one.showings, replace(one.showings[0], title="Odd", rule="Be odd."))
        )
        for one in store.preferences.items
    ]
    store.preferences = MemoryLog(odd)
    store.fail_save = VoiceFormatError("WritingStyle.md changed since it was read")
    with pytest.raises(LearningError, match="changed since"):
        consolidate(store, now=WHEN, model=Splitting())
    assert [(g.phrase, g.outcome) for g in store.graduations.items] == [("Odd", Outcome.VETOED)]

    class Full(MemoryLog[Graduation]):
        def append(self, items: Any) -> int:  # noqa: ARG002
            raise OSError(28, "No space left on device", "graduations.jsonl")

    store.graduations = Full()
    with pytest.raises(LearningError, match="changed since"):
        consolidate(store, now=WHEN, model=Splitting())


def test_an_automatic_learn_says_whats_unread_and_ready_when_the_second_count_fails() -> None:
    class Busy(FakeVoiceStore):
        loads = 0

        def load(self) -> Any:
            """Fail from the count after the consolidation on."""
            self.loads += 1
            if self.loads > self.last:
                raise VoiceFormatError("WritingStyle.md: not valid UTF-8")
            return super().load()

        last = 10**6

    store = Busy(voice=voice_of(settings=Settings(name="mine", inferences=1)))
    for day in range(4):
        learn(store, day)
    for _ in range(3):
        recount(store, now=WHEN, model=Reader())
    learn(store, 4)
    automatic = Settings(name="mine", inferences=1, graduation="automatic", graduate_after=3)
    store.voice = replace(store.voice, settings=automatic)
    # The learn's own count, the look at the setting and the consolidation, but not its count.
    store.loads, store.last = 0, 4
    learned = learn(store, 5)
    assert "can't be counted" in (learned.uncounted or "")
    assert ([p.title for p in learned.preferences], learned.unread) == ([LEAD], 3)


def test_learns_against_a_preference_hold_it_back() -> None:
    store = ready()
    learned = learn(store, 3, Reader(against=True))
    (found,) = preferences_on_record(store)
    assert (found.shown, found.against, learned.preferences) == (3, 1, ())


def test_graduations_that_cant_be_read_leave_the_preferences_offered() -> None:
    class Damaged(MemoryLog[Graduation]):
        def read(self) -> list[Graduation]:
            raise ValueError("line 1")

    store = ready()
    store.graduations = Damaged()
    counted = recount(store, now=WHEN)
    assert [p.title for p in counted.preferences] == [LEAD]
