"""Preferences: what edits given no reason show, read by the model, kept and counted."""

import json
from datetime import UTC, datetime, timedelta

import pytest

from fakes import FakeModel, voice_of
from voice_learner.core.pairs import Channel, Pair
from voice_learner.core.preferences import (
    EDITS_SHOWN,
    Inference,
    Preference,
    PreferenceFormatError,
    Showing,
    infer,
    inference_from_line,
    inference_to_line,
    pending,
    tally,
)
from voice_learner.ports.model import Completion, ModelUnavailableError, Usage

WHEN = datetime(2026, 12, 20, 9, 30, tzinfo=UTC)
LEAD = "Lead With the Point"
LEAD_RULE = "Put the conclusion in the first sentence."
RULES = "## 1. Fewer Words\n\nConcise. Cut qualifiers.\n"


def pair(text: str = "a", *, day: int = 0, before: str | None = None, after: str = "") -> Pair:
    before = f"Before {text}." if before is None else before
    after = after or f"After {text}."
    return Pair(before, after, Channel.BEFORE_AFTER, WHEN + timedelta(days=day))


def said(*preferences: dict[str, object]) -> str:
    return json.dumps({"preferences": list(preferences)})


def new(
    title: str = LEAD, rule: str = LEAD_RULE, edits: tuple[int, ...] = (1,)
) -> dict[str, object]:
    return {"recorded": None, "title": title, "rule": rule, "edits": list(edits), "against": False}


def again(
    number: int, edits: tuple[int, ...] = (1,), *, against: bool = False
) -> dict[str, object]:
    return {"recorded": f"P{number}", "edits": list(edits), "against": against}


def shown(*pairs: Pair, title: str = LEAD, against: bool = False) -> Inference:
    ids = tuple(p.id for p in pairs)
    return Inference(ids, (Showing(title, LEAD_RULE, ids, against),), WHEN)


# What waits to be read.


def test_each_learns_edits_are_one_call_the_newest_learn_first() -> None:
    old, other, recent = pair("a"), pair("b"), pair("c", day=1)
    assert pending([], [old, other, recent]) == [(recent,), (old, other)]


def test_an_edit_read_already_isnt_read_again_even_when_it_showed_nothing() -> None:
    read, waiting = pair("a"), pair("b", day=1)
    assert pending([Inference((read.id,), (), WHEN)], [read, waiting]) == [(waiting,)]


def test_an_edit_recorded_twice_is_read_once_in_the_earliest_learn_with_it() -> None:
    first, twice = pair("a"), pair("a", day=1)
    assert pending([], [twice, first]) == [(first,)]


def test_a_long_learn_is_read_in_batches() -> None:
    pairs = [pair(str(n)) for n in range(EDITS_SHOWN + 1)]
    assert [len(batch) for batch in pending([], pairs)] == [EDITS_SHOWN, 1]


# Counting.


def test_a_preference_counts_once_a_learn_however_many_edits_show_it() -> None:
    one, two, three = pair("a"), pair("b"), pair("c", day=1)
    (found,) = tally([shown(one, two), shown(three)], [one, two, three])
    assert found == Preference(LEAD, LEAD_RULE, 2, 0, (one.id, two.id, three.id))
    assert found.net == 2


def test_a_learn_read_in_two_batches_still_counts_once() -> None:
    one, two = pair("a"), pair("b")
    (found,) = tally([shown(one), shown(two)], [one, two])
    assert found.shown == 1


def test_learns_that_go_the_other_way_count_against_it() -> None:
    pairs = [pair(str(day), day=day) for day in range(3)]
    records = [shown(pairs[0]), shown(pairs[1]), shown(pairs[2], against=True)]
    (found,) = tally(records, pairs)
    assert (found.shown, found.against, found.net) == (2, 1, 1)
    assert found.pairs == (pairs[0].id, pairs[1].id)


def test_an_edit_the_learner_no_longer_learns_from_stops_counting() -> None:
    one, two = pair("a"), pair("b", day=1)
    (found,) = tally([shown(one), shown(two)], [two])
    assert (found.shown, found.pairs) == (1, (two.id,))
    assert tally([shown(one)], []) == []


def test_a_preference_is_the_same_whatever_the_case_of_its_title() -> None:
    one, two = pair("a"), pair("b", day=1)
    records = [shown(one), shown(two, title=LEAD.lower())]
    (found,) = tally(records, [one, two])
    assert (found.title, found.shown) == (LEAD, 2)


def test_an_edit_two_records_read_counts_as_the_first_read_it() -> None:
    one = pair("a")
    assert [p.title for p in tally([shown(one), shown(one, title="Other")], [one])] == [LEAD]


def test_the_most_shown_come_first() -> None:
    pairs = [pair(str(day), day=day) for day in range(3)]
    records = [shown(pairs[0], title="Once"), shown(pairs[1]), shown(pairs[2])]
    assert [p.title for p in tally(records, pairs)] == [LEAD, "Once"]


# Asking the model.


def test_the_model_sees_the_edits_the_rules_and_whats_on_record() -> None:
    old, fresh = pair("old"), pair("new", day=1)
    cut = Pair("Gone.", "", Channel.BEFORE_AFTER, fresh.recorded_at)
    model = FakeModel([said(again(1))])
    known = tally([shown(old)], [old])
    infer(voice_of(RULES), [(fresh, cut)], known, model, at_most=5, now=WHEN)
    ((system, prompt),) = model.calls
    assert "Cut qualifiers." in system
    assert all(text in prompt for text in ("Before new.", "After new.", "Gone."))
    assert f"P1. {LEAD}: {LEAD_RULE}" in prompt


def test_a_preference_worded_anew_joins_the_one_on_record() -> None:
    old, fresh = pair("old"), pair("new", day=1)
    known = tally([shown(old)], [old])
    read = infer(voice_of(), [(fresh,)], known, FakeModel([said(again(1))]), at_most=5, now=WHEN)
    (record,) = read.inferences
    assert record == Inference((fresh.id,), (Showing(LEAD, LEAD_RULE, (fresh.id,)),), WHEN)
    assert (read.done, read.failed) == (1, None)


def test_one_call_can_name_what_the_call_before_it_stated() -> None:
    batches = [(pair("a", day=1),), (pair("b"),)]
    model = FakeModel([said(new()), said(again(1, against=True))])
    read = infer(voice_of(), batches, [], model, at_most=5, now=WHEN)
    assert [s.title for r in read.inferences for s in r.showings] == [LEAD, LEAD]
    assert read.inferences[1].showings[0].against


def test_edits_that_show_nothing_are_kept_as_read() -> None:
    one = pair("a")
    read = infer(voice_of(), [(one,)], [], FakeModel([said()]), at_most=5, now=WHEN)
    assert read.inferences == (Inference((one.id,), (), WHEN),)


def test_only_the_edits_a_preference_names_show_it() -> None:
    one, two, three = pair("a"), pair("b"), pair("c")
    model = FakeModel([said(new(edits=(3, 1)))])
    read = infer(voice_of(), [(one, two, three)], [], model, at_most=5, now=WHEN)
    assert read.inferences[0].showings[0].pairs == (one.id, three.id)


def test_a_preference_a_rule_states_already_is_dropped() -> None:
    model = FakeModel([said(new(title="2. FEWER WORDS"))])
    read = infer(voice_of(RULES), [(pair(),)], [], model, at_most=5, now=WHEN)
    assert read.inferences[0].showings == ()


def test_a_preference_thats_a_rule_now_isnt_shown_as_on_record() -> None:
    old = pair("old")
    model = FakeModel([said()])
    voice = voice_of(f"## {LEAD}\n\n{LEAD_RULE}\n")
    infer(voice, [(pair("new", day=1),)], tally([shown(old)], [old]), model, at_most=5, now=WHEN)
    assert "on record:" not in model.calls[0][1]


def test_a_new_title_thats_on_record_is_the_one_on_record() -> None:
    old = pair("old")
    known = tally([shown(old)], [old])
    model = FakeModel([said(new(title=LEAD.upper(), rule="Something else."))])
    read = infer(voice_of(), [(pair("new", day=1),)], known, model, at_most=5, now=WHEN)
    showing = read.inferences[0].showings[0]
    assert (showing.title, showing.rule) == (LEAD, LEAD_RULE)


def test_one_preference_named_twice_in_a_reply_is_one_showing() -> None:
    one, two = pair("a"), pair("b")
    model = FakeModel([said(new(edits=(1,)), new(edits=(2,)))])
    read = infer(voice_of(), [(one, two)], [], model, at_most=5, now=WHEN)
    (showing,) = read.inferences[0].showings
    assert showing.pairs == (one.id, two.id)


def test_text_that_would_break_the_rules_file_is_kept_on_one_line() -> None:
    model = FakeModel([said(new(title="## 4. Short\nOnes", rule="Keep it short.\n\n## Sneaky"))])
    read = infer(voice_of(), [(pair(),)], [], model, at_most=5, now=WHEN)
    showing = read.inferences[0].showings[0]
    assert (showing.title, showing.rule) == ("Short Ones", "Keep it short. ## Sneaky")


def test_no_more_than_at_most_calls_are_made() -> None:
    batches = [(pair(str(day), day=day),) for day in range(3)]
    model = FakeModel([said(), said()])
    read = infer(voice_of(), batches, [], model, at_most=2, now=WHEN)
    assert (read.done, len(model.calls)) == (2, 2)


@pytest.mark.parametrize(
    "reply",
    [
        "not json",
        "{}",
        '{"preferences": {}}',
        '{"preferences": ["x"]}',
        said({**new(), "recorded": 1}),
        said({**new(), "recorded": "P1"}),
        said({**new(), "recorded": "P0"}),
        said({**new(), "recorded": "1"}),
        said({**new(), "recorded": True}),
        said({**new(), "title": " "}),
        said({**new(), "title": "## 2."}),
        said({**new(), "rule": None}),
        said({**new(), "edits": []}),
        said({**new(), "edits": [2]}),
        said({**new(), "edits": [0]}),
        said({**new(), "edits": [True]}),
        said({**new(), "edits": "1"}),
        said({**new(), "against": "no"}),
        said({**new(), "against": True}),
        said({**new(), "title": "\ud800"}),
    ],
)
def test_a_reply_that_cant_be_used_keeps_nothing_and_the_next_learn_is_still_read(
    reply: str,
) -> None:
    bad, good = pair("a", day=1), pair("b")
    read = infer(voice_of(), [(bad,), (good,)], [], FakeModel([reply, said()]), at_most=5, now=WHEN)
    assert [record.pairs for record in read.inferences] == [(good.id,)]
    assert read.done == 1
    assert read.failed is not None
    assert "can't be used" in read.failed


def test_a_model_thats_down_ends_the_round_and_keeps_what_came_before() -> None:
    class Failing:
        calls = 0

        def complete(self, *, system: str, prompt: str) -> Completion:  # noqa: ARG002
            self.calls += 1
            if self.calls == 2:
                raise ModelUnavailableError("down", usage=Usage(input_tokens=5))
            return Completion(said(), Usage(input_tokens=10), "m")

    model = Failing()
    batches = [(pair(str(day), day=day),) for day in range(3)]
    read = infer(voice_of(), batches, [], model, at_most=5, now=WHEN)
    assert (read.done, model.calls, read.usage.input_tokens) == (1, 2, 15)
    assert read.failed is not None
    assert "down" in read.failed


# The record.


def test_an_inference_comes_back_from_its_line() -> None:
    for record in (shown(pair("a"), pair("b")), shown(pair(), against=True)):
        assert inference_from_line(inference_to_line(record)) == record
    empty = Inference((pair().id,), (), WHEN)
    assert inference_from_line(inference_to_line(empty)) == empty


def test_a_records_id_is_what_it_says_and_not_when() -> None:
    one = pair()
    assert shown(one).id == Inference((one.id,), shown(one).showings, WHEN + timedelta(1)).id
    assert shown(one).id != shown(one, against=True).id


def line(**changes: object) -> str:
    record = json.loads(inference_to_line(shown(pair())))
    record.update(changes)
    return json.dumps({key: value for key, value in record.items() if value is not ...})


@pytest.mark.parametrize(
    "bad",
    [
        "x",
        "[]",
        line(v=2),
        line(v=True),
        line(extra=1),
        line(pairs=...),
        line(pairs=[]),
        line(pairs=[1]),
        line(showings=None),
        line(showings=["x"]),
        line(showings=[{"title": "T"}]),
        line(showings=[{"title": "T", "rule": "R", "pairs": ["x"], "against": 0}]),
        line(showings=[{"title": "T", "rule": "R", "pairs": ["elsewhere"], "against": False}]),
        line(showings=[{"title": " ", "rule": "R", "pairs": ["x"], "against": False}]),
        line(showings=[{"title": "T", "rule": "R", "pairs": [], "against": False}]),
        line(at="0001-01-01T00:00:00+14:00"),
        line(at=3),
        line(at="today"),
        line(at="2026-12-20T09:30:00"),
        line(id="0"),
    ],
)
def test_a_line_that_isnt_an_inference_as_written_is_refused(bad: str) -> None:
    with pytest.raises(PreferenceFormatError):
        inference_from_line(bad)
