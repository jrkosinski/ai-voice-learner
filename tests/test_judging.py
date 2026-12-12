"""Judging: the model's verdicts on the record's texts, for the rules code can't check."""

import json
from datetime import UTC, datetime

import pytest

from fakes import FakeModel, judging, voice_of
from voice_learner.core.evidence import Sample, key
from voice_learner.core.judging import (
    LOOSE,
    Item,
    Judgment,
    JudgmentFormatError,
    judge,
    judged_rules,
    judgment_from_line,
    judgment_to_line,
    pending,
    valid,
)
from voice_learner.core.pairs import Channel, Pair
from voice_learner.ports.model import Completion, ModelUnavailableError, Usage

WHEN = datetime(2026, 12, 12, 9, 30, tzinfo=UTC)
EARLIER = datetime(2026, 12, 11, 9, 30, tzinfo=UTC)
RULES = """\
# Style

## 1. Banned Words

A short list.

```voice
[[banned]]
word = "genuinely"

[[banned]]
description = "an invented everyday moment"
examples = ["an ordinary Tuesday", "at 2 a.m. when the pager goes off"]
```

## 2. No Em-Dashes

Use a comma.

```voice
[[banned]]
pattern = "\\u2014"
```

## 3. Say the Thing

Delete the sentence. If no fact disappeared, cut it.

```voice
pinned = true
```

## 4. Pinned Only

```voice
pinned = true
```
"""
VOICE = voice_of(RULES)
SHOWN = judged_rules(VOICE)


def pair(before: str, after: str, when: datetime = WHEN) -> Pair:
    return Pair(before, after, Channel.FILE_EDIT, when)


def verdict(text: str, rule: str, breaks: bool) -> Judgment:
    return Judgment(key(text), rule, SHOWN[rule].about, breaks, WHEN)


# What the model judges.


def test_the_model_judges_prose_rules_and_loose_patterns_and_code_the_rest() -> None:
    assert list(SHOWN) == ["Banned Words", "Say the Thing"]
    assert SHOWN["Say the Thing"].text == (
        "## Say the Thing\n\nDelete the sentence. If no fact disappeared, cut it."
    )
    assert SHOWN["Banned Words"].text == (
        f"## Banned Words\n\n{LOOSE}\n\n"
        '- an invented everyday moment, as in "an ordinary Tuesday", '
        '"at 2 a.m. when the pager goes off"'
    )


def test_prose_after_a_rules_block_stays_a_paragraph_of_its_own() -> None:
    rules = "## Rule\n\nFirst.\n\n```voice\npinned = true\n```\nSecond.\n"
    assert judged_rules(voice_of(rules))["Rule"].text == "## Rule\n\nFirst.\n\nSecond."


def test_a_rule_is_known_by_its_prose_or_its_loose_patterns_and_the_heading_doesnt_count() -> None:
    renumbered = judged_rules(voice_of(RULES.replace("## 3. Say the Thing", "## 7. Say the Thing")))
    assert renumbered["Say the Thing"].about == SHOWN["Say the Thing"].about
    unpinned = judged_rules(voice_of(RULES.replace("pinned = true\n```\n\n## 4", "```\n\n## 4")))
    assert unpinned["Say the Thing"].about == SHOWN["Say the Thing"].about
    reworded = judged_rules(voice_of(RULES.replace("cut it.", "it was scaffolding.")))
    assert reworded["Say the Thing"].about != SHOWN["Say the Thing"].about
    assert reworded["Banned Words"].about == SHOWN["Banned Words"].about
    another = judged_rules(voice_of(RULES.replace("an ordinary Tuesday", "a rainy Monday")))
    assert another["Banned Words"].about != SHOWN["Banned Words"].about


def test_verdicts_hold_for_the_rules_as_they_stand_and_the_first_one_counts() -> None:
    kept = verdict("a", "Say the Thing", True)
    stale = Judgment(key("a"), "Say the Thing", "0" * 16, False, WHEN)
    gone = Judgment(key("a"), "No Longer Here", "0" * 16, True, WHEN)
    later = verdict("a", "Say the Thing", False)
    assert valid([stale, gone, kept, later], SHOWN) == {(key("a"), "Say the Thing"): True}


# What waits.


def test_pending_lists_the_edits_newest_first_then_the_samples_cuts_and_repeats_left_out() -> None:
    older, newer = pair("old before", "old after", EARLIER), pair("new before", "new after")
    cut, again = pair("gone", ""), pair("new before", "new after", EARLIER)
    samples = [Sample("a.md", "One.\n\n> Quoted.\n\nTwo.\n"), Sample("b.txt", "One.\n")]
    items = pending(VOICE, [older, cut, newer, again], samples, {})
    both = ("Banned Words", "Say the Thing")
    assert items == [
        Item("new before", "new after", both),
        Item("old before", "old after", both),
        Item(None, "One.", both),
        Item(None, "Two.", both),
    ]


def test_a_paragraph_that_appears_twice_is_judged_once() -> None:
    samples = [Sample("a.md", "Added.\n\nSame.\n"), Sample("b.md", "Same.\n")]
    items = pending(VOICE, [pair("", "Added.")], samples, {})
    assert [item.after for item in items] == ["Added.", "Same."]


def test_an_added_paragraph_is_own_writing_judged_alone() -> None:
    assert pending(VOICE, [pair("", "Added.")], [], {}) == [
        Item(None, "Added.", ("Banned Words", "Say the Thing"))
    ]


def test_a_text_judged_already_isnt_asked_about_again() -> None:
    judged = {
        (key("before"), "Banned Words"): False,
        (key("before"), "Say the Thing"): True,
        (key("after"), "Banned Words"): False,
    }
    assert pending(VOICE, [pair("before", "after")], [], judged) == [
        Item(None, "after", ("Say the Thing",))
    ]
    judged[(key("after"), "Say the Thing")] = False
    assert pending(VOICE, [pair("before", "after")], [], judged) == []


def test_an_edit_is_asked_about_the_rules_either_of_its_texts_waits_on() -> None:
    judged = {(key("before"), "Banned Words"): False, (key("after"), "Say the Thing"): True}
    assert pending(VOICE, [pair("before", "after")], [], judged) == [
        Item("before", "after", ("Banned Words", "Say the Thing"))
    ]


def test_a_text_two_edits_share_is_asked_about_by_the_first_alone() -> None:
    newer, older = pair("a", "b"), pair("a", "c", EARLIER)
    both = ("Banned Words", "Say the Thing")
    assert pending(VOICE, [older, newer], [], {}) == [Item("a", "b", both), Item(None, "c", both)]
    shared_after = [pair("a", "b"), pair("d", "b", EARLIER)]
    assert pending(VOICE, shared_after, [], {}) == [Item("a", "b", both), Item(None, "d", both)]
    samples = [Sample("a.md", "b\n")]
    assert pending(VOICE, [pair("a", "b")], samples, {}) == [Item("a", "b", both)]


def test_a_verdict_given_earlier_in_the_round_is_dropped() -> None:
    model = judging(lambda tag, _title: tag == "before")
    items = [Item("a", "b", ("Say the Thing",)), Item("a", "c", ("Say the Thing",))]
    judged = judge(VOICE, items, model, judged={}, at_most=5, now=WHEN)
    assert [(j.text, j.breaks) for j in judged.judgments] == [
        (key("a"), True),
        (key("b"), False),
        (key("c"), False),
    ]


def test_a_voice_with_nothing_for_the_model_to_judge_has_nothing_pending() -> None:
    code_only = voice_of('## Words\n\n```voice\n[[banned]]\nword = "genuinely"\n```\n')
    assert pending(code_only, [pair("a", "b")], [Sample("a.md", "One.\n")], {}) == []


# Asking.


def asked(model: FakeModel) -> list[str]:
    return [prompt for _, prompt in model.calls]


def test_each_item_is_one_call_with_the_rules_in_the_system_prompt() -> None:
    model = judging(lambda tag, title: tag == "before" and title == "Say the Thing")
    items = pending(VOICE, [pair("Here is the thing.", "The thing.")], [], {})
    judged = judge(VOICE, items, model, judged={}, at_most=20, now=WHEN)
    (system, prompt), *_ = model.calls
    assert system.endswith(
        "<rules>\n"
        + SHOWN["Banned Words"].text
        + "\n\n"
        + SHOWN["Say the Thing"].text
        + "\n</rules>"
    )
    assert "<before>\nHere is the thing.\n</before>\n<after>\nThe thing.\n</after>" in prompt
    assert prompt.endswith("- Banned Words\n- Say the Thing")
    assert judged.done == 1
    assert judged.failed is None
    assert set(judged.judgments) == {
        verdict("Here is the thing.", "Banned Words", False),
        verdict("Here is the thing.", "Say the Thing", True),
        verdict("The thing.", "Banned Words", False),
        verdict("The thing.", "Say the Thing", False),
    }


def test_a_paragraph_is_asked_about_alone_and_answered_with_one_verdict_a_rule() -> None:
    model = judging(lambda _tag, title: title == "Banned Words")
    judged = judge(
        VOICE,
        [Item(None, "On a Tuesday.", ("Banned Words",))],
        model,
        judged={},
        at_most=1,
        now=WHEN,
    )
    assert "<text>\nOn a Tuesday.\n</text>" in asked(model)[0]
    assert judged.judgments == (verdict("On a Tuesday.", "Banned Words", True),)


def test_the_cap_is_how_many_items_one_round_asks_about() -> None:
    model = judging()
    items = [Item(None, text, ("Say the Thing",)) for text in ("a", "b", "c")]
    judged = judge(VOICE, items, model, judged={}, at_most=2, now=WHEN)
    assert len(model.calls) == 2
    assert judged.done == 2
    assert [j.text for j in judged.judgments] == [key("a"), key("b")]


def test_a_verdict_given_before_is_dropped_not_replaced() -> None:
    model = judging(True)
    known = {(key("before"), "Say the Thing"): False}
    item = Item("before", "after", ("Say the Thing",))
    judged = judge(VOICE, [item], model, judged=known, at_most=1, now=WHEN)
    assert judged.judgments == (verdict("after", "Say the Thing", True),)


def test_titles_come_back_with_numbers_or_heading_marks_or_in_another_case() -> None:
    model = FakeModel(
        answers=[json.dumps({"## 3. say the thing": {"before": True, "after": False}})]
    )
    item = Item("b", "a", ("Say the Thing",))
    judged = judge(VOICE, [item], model, judged={}, at_most=1, now=WHEN)
    assert [(j.rule, j.breaks) for j in judged.judgments] == [
        ("Say the Thing", True),
        ("Say the Thing", False),
    ]


@pytest.mark.parametrize(
    ("answer", "problem"),
    [
        ("not json", "isn't JSON"),
        ("[]", "isn't a JSON object"),
        ('{"Banned Words": {"before": true, "after": false}}', "no verdict on 'Say the Thing'"),
        ('{"Banned Words": true, "Say the Thing": true}', "must say before and after"),
        (
            '{"Banned Words": {"before": true}, "Say the Thing": {"before": true, "after": false}}',
            "must say before and after",
        ),
        (
            '{"Banned Words": {"before": "yes", "after": false}, '
            '"Say the Thing": {"before": true, "after": false}}',
            "must be true or false",
        ),
    ],
)
def test_an_answer_that_cant_be_read_ends_the_round_with_nothing_kept_from_it(
    answer: str, problem: str
) -> None:
    model = FakeModel(answers=[answer, "never asked"])
    items = [Item("b", "a", ("Banned Words", "Say the Thing")), Item(None, "c", ("Say the Thing",))]
    judged = judge(VOICE, items, model, judged={}, at_most=5, now=WHEN)
    assert judged.judgments == ()
    assert judged.done == 0
    assert judged.failed is not None
    assert problem in judged.failed
    assert len(model.calls) == 1


def test_a_paragraphs_verdict_must_be_one_boolean_and_the_failure_names_a_paragraph() -> None:
    model = FakeModel(answers=['{"Say the Thing": {"before": true, "after": false}}'])
    judged = judge(
        VOICE, [Item(None, "c", ("Say the Thing",))], model, judged={}, at_most=5, now=WHEN
    )
    assert judged.failed is not None
    assert "verdict on a paragraph" in judged.failed
    assert "must be true or false" in judged.failed


def test_a_model_that_fails_ends_the_round_and_keeps_what_was_used() -> None:
    class Flaky:
        calls = 0

        def complete(self, **_kwargs: str) -> Completion:
            self.calls += 1
            if self.calls == 2:
                raise ModelUnavailableError("overloaded", usage=Usage(input_tokens=4))
            return Completion(json.dumps({"Say the Thing": True}), Usage(output_tokens=1), "m")

    items = [Item(None, text, ("Say the Thing",)) for text in ("a", "b", "c")]
    judged = judge(VOICE, items, Flaky(), judged={}, at_most=5, now=WHEN)
    assert [j.text for j in judged.judgments] == [key("a")]
    assert judged.done == 1
    assert judged.failed is not None
    assert "overloaded" in judged.failed
    assert judged.usage == Usage(input_tokens=4, output_tokens=1)


# The record.


def test_a_judgment_is_written_as_one_line_and_read_back() -> None:
    judgment = verdict("a", "Say the Thing", True)
    line = judgment_to_line(judgment)
    record = json.loads(line)
    assert record == {
        "v": 1,
        "id": judgment.id,
        "text": key("a"),
        "rule": "Say the Thing",
        "about": SHOWN["Say the Thing"].about,
        "breaks": True,
        "at": "2026-12-12T09:30:00+00:00",
    }
    assert judgment_from_line(line) == judgment
    assert len(judgment.id) == 16


def test_a_judgments_id_is_its_verdict_not_its_time() -> None:
    one = verdict("a", "Say the Thing", True)
    assert one.id == Judgment(key("a"), "Say the Thing", one.about, True, EARLIER).id
    assert one.id != verdict("a", "Say the Thing", False).id


@pytest.mark.parametrize(
    ("line", "problem"),
    [
        ("{", "not valid JSON"),
        ("[]", "a JSON object"),
        ('{"v": 2}', "format version"),
        ('{"v": 1, "colour": 1}', "unknown field"),
        ('{"v": 1, "text": 3}', "'text' must be text"),
        (
            '{"v": 1, "text": "a", "rule": "r", "about": "b", "at": "x", "breaks": 1}',
            "true or false",
        ),
        ('{"v": 1, "text": "a", "rule": "r", "about": "b", "at": "x", "breaks": true}', "ISO time"),
        (
            '{"v": 1, "text": " ", "rule": "r", "about": "b", "at": "2026-12-12T09:30:00+00:00", '
            '"breaks": true}',
            "needs its text",
        ),
        (
            '{"v": 1, "text": "a", "rule": "r", "about": "b", "at": "2026-12-12T09:30:00", '
            '"breaks": true}',
            "time zone",
        ),
        (
            '{"v": 1, "text": "a", "rule": "r", "about": "b", "at": "0001-01-01T00:00:00+05:00", '
            '"breaks": true}',
            "out of range",
        ),
        (
            '{"v": 1, "id": "nope", "text": "a", "rule": "r", "about": "b", '
            '"at": "2026-12-12T09:30:00+00:00", "breaks": true}',
            "doesn't match",
        ),
    ],
)
def test_a_line_that_isnt_a_judgment_as_written_is_refused(line: str, problem: str) -> None:
    with pytest.raises(JudgmentFormatError, match=problem):
        judgment_from_line(line)


def test_a_judgment_refuses_bad_values() -> None:
    with pytest.raises(ValueError, match="breaks"):
        Judgment("a", "r", "b", 1, WHEN)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="rule"):
        Judgment("a", "", "b", True, WHEN)
    with pytest.raises(ValueError, match="time zone"):
        Judgment("a", "r", "b", True, datetime(2026, 12, 12))
