"""Graduation: candidates checked by the replay gate, written into the rules, and remembered."""

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from fakes import FakeModel, voice_of
from voice_learner.core.documents import Banned, RuleData, parse_rules
from voice_learner.core.graduation import (
    LEARNED,
    Graduation,
    GraduationFormatError,
    Outcome,
    distance,
    gate,
    gate_preference,
    graduation_from_line,
    graduation_to_line,
    review,
    review_preferences,
    with_graduated,
    with_preference,
)
from voice_learner.core.pairs import Channel, Pair
from voice_learner.core.preferences import Preference
from voice_learner.core.swaps import Candidate
from voice_learner.ports.model import Completion, ModelError, ModelUnavailableError, Usage

WHEN = datetime(2026, 12, 9, 9, 30, tzinfo=UTC)
RULES = """\
## 1. Banned Words

```voice
[[banned]]
word = "leverage"
alternatives = "use"

[[banned]]
pattern = "\\\\bso\\\\b"
```
"""


def candidate(phrase: str = "utilize", **changes: object) -> Candidate:
    fields: dict[str, object] = {
        "phrase": phrase,
        "taken_out": 3,
        "swapped_for": (("use", 2), ("employ", 1)),
        "cut": 0,
        "put_back": 0,
        "rule": None,
    }
    fields.update(changes)
    return Candidate(**fields)  # type: ignore[arg-type]


def record(outcome: Outcome = Outcome.GRADUATED, **changes: object) -> Graduation:
    fields: dict[str, object] = {
        "outcome": outcome,
        "phrase": "utilize",
        "alternatives": ("use", "employ"),
        "rule": LEARNED,
        "taken_out": 3,
        "at": WHEN,
    }
    fields.update(changes)
    return Graduation(**fields)  # type: ignore[arg-type]


# Distance.


def test_distance_counts_words_changed_in_any_case_without_punctuation() -> None:
    assert distance("We use it.", "we use it") == 0
    assert distance("We utilize it.", "We use it.") == 1
    assert distance("We use it.", "We use it now, today.") == 2
    assert distance("", "Two words.") == 2


# Writing a graduate into the rules.


def test_a_new_word_goes_into_the_learned_rule_made_at_the_end() -> None:
    rules, title = with_graduated(voice_of(RULES), candidate())
    assert title == LEARNED
    section = rules.section(LEARNED)
    assert section.number == 2
    assert section.data.banned == (Banned(words=("utilize",), alternatives=("use", "employ")),)
    grown = voice_of(rules.render())
    again, _ = with_graduated(grown, candidate("went wrong", swapped_for=(("didn't stick", 3),)))
    assert again.section(LEARNED).data.banned[1] == Banned(
        words=("went wrong",), alternatives=("didn't stick",)
    )
    assert rules.source == RULES


def test_a_cut_word_goes_in_with_no_alternatives() -> None:
    rules, _ = with_graduated(voice_of(), candidate("really", swapped_for=(), cut=3))
    assert rules.section(LEARNED).data.banned == (Banned(words=("really",)),)


def test_a_word_banned_already_gains_its_new_alternatives_in_its_own_entry() -> None:
    banned = candidate("leverage", swapped_for=(("apply", 3),), rule="Banned Words")
    rules, title = with_graduated(voice_of(RULES), banned)
    assert title == "Banned Words"
    assert rules.section("Banned Words").data.banned[0] == Banned(
        words=("leverage",), alternatives=("use", "apply")
    )


def test_a_pattern_takes_no_alternatives_from_here() -> None:
    banned = candidate("so", swapped_for=(("then", 3),), rule="Banned Words")
    with pytest.raises(ValueError, match="pattern"):
        with_graduated(voice_of(RULES), banned)


# The gate.

PAST = [
    Pair("We utilize the tool.", "We use the tool.", Channel.FILE_EDIT, WHEN),
    Pair("They utilize it well.", "They use it well.", Channel.FILE_EDIT, WHEN + timedelta(1)),
    Pair("It reports weekly.", "It reports each week.", Channel.FILE_EDIT, WHEN),
    Pair("", "We utilize nothing.", Channel.FILE_EDIT, WHEN),
]


def rewriter(fix: str) -> FakeModel:
    """A model that rewrites a text as it was, and fixes a find into `fix`."""

    def answer(_system: str, prompt: str) -> str:
        text = prompt.split("<text>\n", 1)[1].split("\n</text>", 1)[0]
        return text.replace("utilize", fix) if "found" in prompt else text

    return FakeModel(answers=answer)


def test_the_gate_rewrites_past_befores_holding_the_word_and_fixes_the_word_only() -> None:
    voice = voice_of(RULES)
    rules, _ = with_graduated(voice, candidate())
    model = rewriter("use")
    gated = gate(candidate(), voice=voice, rules=rules, pairs=PAST, model=model, replays=4)
    assert (gated.vetoed, gated.with_rule, gated.without, gated.edits) == (False, 0.0, 1.0, 2)
    assert len(model.calls) == 4
    assert "They utilize it well." in model.calls[0][1]


def test_the_gate_vetoes_a_rule_that_takes_drafts_further_from_the_person() -> None:
    voice = voice_of(RULES)
    kept = [
        Pair("We utilize it.", "We utilize it daily.", Channel.FILE_EDIT, WHEN),
        Pair("They utilize all.", "They utilize all of it.", Channel.FILE_EDIT, WHEN),
    ]
    rules, _ = with_graduated(voice, candidate())
    gated = gate(
        candidate(), voice=voice, rules=rules, pairs=kept, model=rewriter("apply"), replays=4
    )
    assert gated.vetoed
    assert gated.with_rule > gated.without


def test_the_gate_rewrites_no_more_than_it_is_given_the_most_recent_first() -> None:
    voice = voice_of(RULES)
    rules, _ = with_graduated(voice, candidate())
    model = rewriter("use")
    gated = gate(candidate(), voice=voice, rules=rules, pairs=PAST, model=model, replays=1)
    assert gated.edits == 1
    assert "They utilize it well." in model.calls[0][1]


def test_a_rewrite_without_the_word_needs_no_fix() -> None:
    voice = voice_of(RULES)
    rules, _ = with_graduated(voice, candidate())
    model = FakeModel(answers=["They use it well.", "We use the tool."])
    gated = gate(candidate(), voice=voice, rules=rules, pairs=PAST, model=model, replays=4)
    assert (gated.vetoed, gated.with_rule, gated.without, len(model.calls)) == (False, 0, 0, 2)


def test_a_gate_with_nothing_to_rewrite_passes() -> None:
    voice = voice_of(RULES)
    rules, _ = with_graduated(voice, candidate())
    gated = gate(
        candidate(), voice=voice, rules=rules, pairs=PAST[2:], model=FakeModel(), replays=4
    )
    assert (gated.vetoed, gated.edits) == (False, 0)


def test_the_gate_vetoes_by_words_an_edit_whatever_the_rewrite_changed_besides() -> None:
    voice = voice_of(RULES)
    rules, _ = with_graduated(voice, candidate())
    other = "Entirely other words here, we utilize it now."
    far = [Pair("We utilize it.", other, Channel.FILE_EDIT, WHEN)]
    gated = gate(candidate(), voice=voice, rules=rules, pairs=far, model=rewriter("use"), replays=4)
    assert (gated.with_rule, gated.without, gated.vetoed) == (6.0, 5.0, True)


# What's held back.


def test_a_graduate_the_person_took_out_is_noticed_and_held_back() -> None:
    rules = parse_rules(RULES)
    eligible, removed = review([candidate()], [record()], rules, counts={}, threshold=3, now=WHEN)
    assert eligible == []
    assert removed == [Graduation(Outcome.REMOVED, "utilize", ("use", "employ"), LEARNED, 3, WHEN)]


def test_a_graduate_still_there_holds_nothing_back() -> None:
    rules, _ = with_graduated(voice_of(RULES), candidate())
    new = candidate("utilize", swapped_for=(("apply", 3),), rule=LEARNED)
    assert review([new], [record()], rules, counts={}, threshold=3, now=WHEN) == ([new], [])


def test_alternatives_the_person_took_out_are_noticed() -> None:
    banned = record(phrase="leverage", alternatives=("apply",), rule="Banned Words")
    _, removed = review([], [banned], parse_rules(RULES), counts={}, threshold=3, now=WHEN)
    assert [graduate.outcome for graduate in removed] == [Outcome.REMOVED]


@pytest.mark.parametrize("outcome", [Outcome.VETOED, Outcome.REMOVED])
def test_a_word_vetoed_or_removed_comes_back_after_the_threshold_in_new_learns(
    outcome: Outcome,
) -> None:
    rules = parse_rules(RULES)
    held = [record(outcome)]
    assert review([candidate(taken_out=5)], held, rules, counts={}, threshold=3, now=WHEN) == (
        [],
        [],
    )
    back = candidate(taken_out=6)
    assert review([back], held, rules, counts={}, threshold=3, now=WHEN) == ([back], [])


def test_the_latest_record_of_a_word_decides() -> None:
    rules, _ = with_graduated(voice_of(RULES), candidate())
    history = [record(Outcome.VETOED, taken_out=1), record(taken_out=4)]
    new = candidate(swapped_for=(("apply", 3),), rule=LEARNED)
    assert review([new], history, rules, counts={}, threshold=3, now=WHEN) == ([new], [])


# The record.


def test_a_graduation_comes_back_from_its_line() -> None:
    for graduate in (record(), record(Outcome.VETOED, distances=(2.5, 1.0), rule=None)):
        line = graduation_to_line(graduate)
        assert "\n" not in line
        assert graduation_from_line(line) == graduate
    assert record().id != record(taken_out=4).id


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"v": 2}, "version"),
        ({"outcome": "maybe"}, "outcome"),
        ({"extra": 1}, "extra"),
        ({"phrase": ""}, "phrase"),
        ({"alternatives": "use"}, "alternatives"),
        ({"alternatives": [3]}, "alternatives"),
        ({"phrase": 3}, "phrase"),
        ({"rule": 3}, "rule"),
        ({"taken_out": -1}, "taken_out"),
        ({"taken_out": True}, "taken_out"),
        ({"at": "today"}, "at"),
        ({"at": "2026-12-09T09:30:00"}, "time zone"),
        ({"distances": [1]}, "distances"),
        ({"id": "0" * 16}, "id"),
    ],
)
def test_a_line_that_isnt_a_graduation_as_written_is_refused(
    change: dict[str, object], message: str
) -> None:
    line = json.loads(graduation_to_line(record(distances=(1.0, 2.0))))
    line.update(change)
    with pytest.raises(GraduationFormatError, match=message):
        graduation_from_line(json.dumps(line))


@pytest.mark.parametrize("line", ["not json", "[1]"])
def test_a_line_that_isnt_an_object_is_refused(line: str) -> None:
    with pytest.raises(GraduationFormatError):
        graduation_from_line(line)


# After the review.


def test_a_word_the_rules_ban_already_isnt_added_again() -> None:
    rules, _ = with_graduated(voice_of(RULES), candidate())
    with pytest.raises(ValueError, match="already"):
        with_graduated(voice_of(rules.render()), candidate())


def test_a_graduate_still_there_holds_back_a_candidate_with_no_rule() -> None:
    rules, _ = with_graduated(voice_of(RULES), candidate())
    eligible, _ = review([candidate()], [record()], rules, counts={}, threshold=3, now=WHEN)
    assert eligible == []


def test_a_phrase_check_cant_find_as_written_is_refused() -> None:
    split = candidate("basically honestly", written="basically, honestly", swapped_for=(), cut=3)
    with pytest.raises(ValueError, match="as written"):
        with_graduated(voice_of(RULES), split)
    whole = candidate("went wrong", written="went wrong")
    assert with_graduated(voice_of(RULES), whole)[1] == LEARNED


def test_a_word_banned_with_punctuation_gains_its_alternatives() -> None:
    rules = '## 1. Short\n\n```voice\n[[banned]]\nword = "e.g."\nalternatives = "like"\n```\n'
    banned = candidate("e.g", swapped_for=(("for example", 3),), rule="Short")
    grown, _ = with_graduated(voice_of(rules), banned)
    assert grown.section("Short").data.banned[0].alternatives == ("like", "for example")
    kept = record(phrase="e.g", alternatives=("for example",), rule="Short")
    assert review([], [kept], grown, counts={}, threshold=3, now=WHEN) == ([], [])


def test_a_removal_records_how_often_the_word_was_taken_out_by_then() -> None:
    _, removed = review(
        [], [record()], parse_rules(RULES), counts={"utilize": 7}, threshold=10, now=WHEN
    )
    assert removed[0].taken_out == 7


def test_a_gate_that_fails_partway_keeps_the_usage_of_the_calls_before() -> None:
    class Flaky:
        def __init__(self) -> None:
            self.calls = 0

        def complete(self, *, system: str, prompt: str) -> Completion:
            self.calls += 1
            if self.calls == 3:
                raise ModelUnavailableError("overloaded", usage=Usage(input_tokens=1))
            text = prompt.split("<text>\n", 1)[1].split("\n</text>", 1)[0] + system[:0]
            return Completion(text, Usage(input_tokens=100), "m")

    voice = voice_of(RULES)
    rules, _ = with_graduated(voice, candidate())
    with pytest.raises(ModelUnavailableError) as raised:
        gate(candidate(), voice=voice, rules=rules, pairs=PAST, model=Flaky(), replays=4)
    assert raised.value.usage == Usage(input_tokens=201)


def test_new_alternatives_are_gated_against_the_ban_as_it_stands() -> None:
    def answer(_system: str, prompt: str) -> str:
        text = prompt.split("<text>\n", 1)[1].split("\n</text>", 1)[0]
        if "found" not in prompt:
            return text
        last = json.loads(prompt.split("instead: ", 1)[1].split("\n", 1)[0])[-1]
        return text.replace("leverage", last)

    voice = voice_of(RULES)
    banned = candidate("leverage", swapped_for=(("apply", 3),), rule="Banned Words")
    rules, _ = with_graduated(voice, banned)
    past = [Pair("We leverage it.", "We apply it.", Channel.FILE_EDIT, WHEN)]
    model = FakeModel(answers=answer)
    gated = gate(banned, voice=voice, rules=rules, pairs=past, model=model, replays=4)
    assert (gated.with_rule, gated.without, len(model.calls)) == (0.0, 1.0, 3)


def test_a_fix_that_isnt_a_cut_is_thrown_away_as_the_cut_pass_would() -> None:
    def answer(_system: str, prompt: str) -> str:
        text = prompt.split("<text>\n", 1)[1].split("\n</text>", 1)[0]
        return text + " And a great deal more besides, added." if "found" in prompt else text

    voice = voice_of(RULES)
    rules, _ = with_graduated(voice, candidate())
    gated = gate(
        candidate(),
        voice=voice,
        rules=rules,
        pairs=PAST,
        model=FakeModel(answers=answer),
        replays=4,
    )
    assert gated.with_rule == gated.without


def test_a_gate_with_nothing_replayed_has_no_distances() -> None:
    voice = voice_of(RULES)
    rules, _ = with_graduated(voice, candidate())
    gated = gate(candidate(), voice=voice, rules=rules, pairs=[], model=FakeModel(), replays=4)
    assert gated.distances is None
    one = gate(candidate(), voice=voice, rules=rules, pairs=PAST, model=rewriter("use"), replays=1)
    assert one.distances == (0.0, 1.0)


# Preferences, graduating as rules of their own.

LEAD = Preference("Lead With the Point", "Put the conclusion first.", 3, 0, ())


def edit(text: str, *, day: int = 0, before: str | None = None, after: str | None = None) -> Pair:
    return Pair(
        f"Because of {text}, we wait." if before is None else before,
        f"We wait. The cause is {text}." if after is None else after,
        Channel.BEFORE_AFTER,
        WHEN + timedelta(days=day),
    )


NO_CONFLICT = '{"contradicts": null}'


def shown_by(*pairs: Pair) -> Preference:
    return replace(LEAD, pairs=tuple(pair.id for pair in pairs))


def learned(outcome: Outcome = Outcome.GRADUATED, **changes: object) -> Graduation:
    fields: dict[str, object] = {"phrase": LEAD.title, "alternatives": (), "rule": LEAD.title}
    return record(outcome, **{**fields, "preference": True, **changes})


def test_a_preference_goes_in_at_the_end_as_a_rule_with_the_date() -> None:
    rules, title = with_preference(voice_of(RULES), LEAD, WHEN)
    section = rules.section(title)
    assert (title, section.number) == (LEAD.title, 2)
    assert "Put the conclusion first." in section.text
    assert "Learned 2026-12-09" in section.text
    assert section.data == RuleData()


def test_a_preference_a_rule_is_titled_after_is_refused() -> None:
    with pytest.raises(ValueError, match="already"):
        with_preference(voice_of("## LEAD with the point\n\nYes.\n"), LEAD, WHEN)


def test_rules_that_end_in_an_open_code_block_take_no_preference() -> None:
    with pytest.raises(ValueError, match="code block"):
        with_preference(voice_of("## One\n\n```\nopen\n"), LEAD, WHEN)


def test_the_gate_rewrites_the_edits_that_show_a_preference_and_holds_them_to_it() -> None:
    one, two, other = edit("rain"), edit("snow", day=1), edit("wind", day=2)
    model = FakeModel([NO_CONFLICT, two.before, two.after, one.before, one.after])
    gated = gate_preference(
        shown_by(one, two), voice=voice_of(RULES), pairs=[one, two, other], model=model, replays=4
    )
    assert (gated.vetoed, gated.edits, gated.with_rule) == (False, 2, 0.0)
    assert gated.without > 0
    assert "Put the conclusion first." not in model.calls[1][1]
    assert "Put the conclusion first." in model.calls[2][1]
    assert two.before in model.calls[2][1]


def test_a_preference_that_contradicts_a_rule_is_vetoed_with_nothing_replayed() -> None:
    one = edit("rain")
    model = FakeModel(['{"contradicts": "1. context first"}'])
    voice = voice_of("## 1. Context First\n\nGive the reason before the conclusion.\n")
    gated = gate_preference(shown_by(one), voice=voice, pairs=[one], model=model, replays=4)
    assert (gated.vetoed, gated.conflict, gated.distances) == (True, "Context First", None)
    assert "Give the reason" in model.calls[0][0]
    assert "Put the conclusion first." in model.calls[0][1]


@pytest.mark.parametrize(
    "reply", ["no", "{}", '{"contradicts": "Elsewhere"}', '{"contradicts": 1}']
)
def test_an_answer_on_contradicting_that_cant_be_used_is_a_model_that_failed(reply: str) -> None:
    one = edit("rain")
    with pytest.raises(ModelError, match="can't be used"):
        gate_preference(
            shown_by(one),
            voice=voice_of(RULES),
            pairs=[one],
            model=FakeModel([reply]),
            replays=4,
        )


def test_the_gate_vetoes_a_preference_that_takes_drafts_further_from_the_person() -> None:
    one = edit("rain")
    model = FakeModel([one.after, "Something else entirely."])
    gated = gate_preference(shown_by(one), voice=voice_of(), pairs=[one], model=model, replays=4)
    assert gated.vetoed


def test_the_gate_replays_no_more_edits_than_its_given_and_none_with_a_side_missing() -> None:
    pairs = [edit(str(day), day=day) for day in range(3)]
    pairs += [edit("cut", day=3, after=""), edit("added", day=4, before="")]
    model = FakeModel(answers=lambda _system, _prompt: "x")
    gated = gate_preference(shown_by(*pairs), voice=voice_of(), pairs=pairs, model=model, replays=2)
    assert (gated.edits, len(model.calls)) == (2, 4)
    assert "Because of 2" in model.calls[0][1]


def test_a_preference_shown_only_by_cuts_passes_with_nothing_replayed() -> None:
    cut = edit("cut", after="")
    gated = gate_preference(
        shown_by(cut), voice=voice_of(), pairs=[cut], model=FakeModel(), replays=4
    )
    assert (gated.vetoed, gated.distances) == (False, None)


def test_a_blank_reply_leaves_the_rewrite_as_it_was() -> None:
    one = edit("rain")
    model = FakeModel([one.after, " "])
    gated = gate_preference(shown_by(one), voice=voice_of(), pairs=[one], model=model, replays=4)
    assert gated.distances == (0.0, 0.0)


def test_a_preference_is_ready_at_the_threshold_net_of_learns_against_it() -> None:
    rules = parse_rules("")
    short, split = replace(LEAD, shown=2), replace(LEAD, title="Split", shown=3, against=1)
    ready, _ = review_preferences([LEAD, short, split], [], rules, threshold=3, now=WHEN)
    assert ready == [LEAD]


def test_a_preference_thats_a_rule_holds_itself_back() -> None:
    rules = parse_rules(f"## {LEAD.title}\n\nYes.\n")
    assert review_preferences([LEAD], [learned()], rules, threshold=3, now=WHEN) == ([], [])


def test_a_preferences_rule_the_person_retitled_is_still_there() -> None:
    rules = parse_rules("## Conclusion First\n\nMine now. Put the conclusion\nfirst. Always.\n")
    assert review_preferences([LEAD], [learned()], rules, threshold=3, now=WHEN) == ([], [])
    with pytest.raises(ValueError, match="already"):
        with_preference(replace(voice_of(), rules=rules), LEAD, WHEN)


def test_a_preference_the_person_took_out_is_recorded_and_held_back() -> None:
    ready, removed = review_preferences(
        [replace(LEAD, shown=5)],
        [learned(distances=(1.0, 2.0))],
        parse_rules(""),
        threshold=3,
        now=WHEN,
    )
    assert ready == []
    assert removed == [learned(Outcome.REMOVED, taken_out=5)]


@pytest.mark.parametrize("outcome", [Outcome.VETOED, Outcome.REMOVED])
def test_a_preference_held_back_returns_once_enough_more_learns_show_it(outcome: Outcome) -> None:
    held, rules = learned(outcome), parse_rules("")
    five, six = replace(LEAD, shown=5), replace(LEAD, shown=6)
    assert review_preferences([five], [held], rules, threshold=3, now=WHEN) == ([], [])
    assert review_preferences([six], [held], rules, threshold=3, now=WHEN) == ([six], [])


def test_a_phrase_and_a_preference_by_one_name_dont_hold_each_other_back() -> None:
    rules = parse_rules("")
    word = candidate("lead with the point")
    held = learned(Outcome.VETOED, phrase="lead with the point")
    assert review([word], [held], rules, counts={}, threshold=3, now=WHEN) == ([word], [])
    banned = record(Outcome.VETOED, phrase="lead with the point")
    assert review_preferences([LEAD], [banned], rules, threshold=3, now=WHEN) == ([LEAD], [])


def test_a_preferences_graduation_comes_back_from_its_line_and_a_phrases_line_is_as_it_was() -> (
    None
):
    assert graduation_from_line(graduation_to_line(learned())) == learned()
    assert "preference" not in json.loads(graduation_to_line(record()))
    line = json.loads(graduation_to_line(learned()))
    with pytest.raises(GraduationFormatError, match="true or false"):
        graduation_from_line(json.dumps({**line, "preference": 1}))


def test_the_rule_a_preference_contradicts_comes_back_from_its_line() -> None:
    vetoed = learned(Outcome.VETOED, conflict="Context First")
    assert graduation_from_line(graduation_to_line(vetoed)) == vetoed
    line = json.loads(graduation_to_line(vetoed))
    with pytest.raises(GraduationFormatError, match="conflict"):
        graduation_from_line(json.dumps({**line, "conflict": 1}))
