"""Questions: what the learner asks when an edit is unclear, and the answers, as lines of JSON."""

import json
from datetime import UTC, datetime, timedelta, timezone

import pytest

from fakes import voice_of
from voice_learner.core.pairs import Reason
from voice_learner.core.questions import (
    Answer,
    Question,
    QuestionFormatError,
    broken_rules,
    entry_from_line,
    entry_to_line,
)
from voice_learner.core.reasons import Reading

WHEN = datetime(2026, 12, 7, 9, 30, tzinfo=UTC)
RULES = """\
## 1. Banned Words

```voice
[[banned]]
word = ["leverage", "leverages"]
alternatives = "use"

[[banned]]
pattern = "\\\\bso\\\\b"
description = "so as a filler"
```
"""


def question(**changes: object) -> Question:
    fields: dict[str, object] = {
        "text": "Was that this once, or is the rule wrong?",
        "pairs": ("a" * 16,),
        "asked_at": WHEN,
        "rule": "Banned Words",
    }
    fields.update(changes)
    return Question(**fields)  # type: ignore[arg-type]


def test_a_questions_id_comes_from_what_it_asks_not_when() -> None:
    assert question().id == question(asked_at=WHEN + timedelta(days=1)).id
    assert question().id != question(text="Another?").id
    assert question().id != question(pairs=("b" * 16,)).id
    assert question().id != question(rule=None).id
    assert len(question().id) == 16


def test_an_answers_id_comes_from_its_question_and_what_it_says_not_when() -> None:
    first = Answer(question().id, Reason(text="this once"), WHEN)
    assert first.id == Answer(question().id, Reason(text="this once"), WHEN + timedelta(days=1)).id
    assert first.id != Answer(question().id, Reason(text="always"), WHEN).id
    assert first.id != Answer(question().id, Reason(text="this once"), WHEN, Reading.ONE_OFF).id
    assert first.id != Answer("b" * 16, Reason(text="this once"), WHEN).id


def test_a_question_and_an_answer_come_back_from_their_lines() -> None:
    asked = question(asked_at=WHEN.astimezone(timezone(timedelta(hours=2))))
    answered = Answer(asked.id, Reason(text="always", tags=frozenset({"tone"})), WHEN, Reading.NOTE)
    for entry in (asked, question(rule=None), answered, Answer(asked.id, Reason(text="x"), WHEN)):
        line = entry_to_line(entry)
        assert "\n" not in line
        assert entry_from_line(line) == entry
    assert asked.asked_at.tzinfo is UTC


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"v": 2}, "version"),
        ({"kind": "guess"}, "kind"),
        ({"extra": 1}, "extra"),
        ({"text": 3}, "text"),
        ({"pairs": "a"}, "pairs"),
        ({"pairs": []}, "pairs"),
        ({"asked_at": "yesterday"}, "asked_at"),
        ({"asked_at": "2026-12-07T09:30:00"}, "time zone"),
        ({"asked_at": "0001-01-01T00:00:00+01:00"}, "range"),
        ({"rule": 1}, "rule"),
        ({"id": "0" * 16}, "id"),
    ],
)
def test_a_question_line_that_isnt_one_as_written_is_refused(
    change: dict[str, object], message: str
) -> None:
    record = json.loads(entry_to_line(question()))
    record.update(change)
    with pytest.raises(QuestionFormatError, match=message):
        entry_from_line(json.dumps(record))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"read_as": "one-off"}, "id"),
        ({"reason": {"text": "edited"}}, "id"),
        ({"answered_at": "0001-01-01T00:00:00+01:00"}, "range"),
        ({"question": 1}, "question"),
        ({"reason": "x"}, "reason"),
        ({"answered_at": 5}, "answered_at"),
        ({"read_as": "maybe"}, "read_as"),
        ({"id": "0" * 16}, "id"),
    ],
)
def test_an_answer_line_that_isnt_one_as_written_is_refused(
    change: dict[str, object], message: str
) -> None:
    record = json.loads(entry_to_line(Answer(question().id, Reason(text="x"), WHEN)))
    record.update(change)
    with pytest.raises(QuestionFormatError, match=message):
        entry_from_line(json.dumps(record))


@pytest.mark.parametrize("line", ["not json", "[1]", '{"v": 1}', '{"v": 1, "kind": "question"}'])
def test_a_line_that_isnt_an_entry_is_refused(line: str) -> None:
    with pytest.raises(QuestionFormatError):
        entry_from_line(line)


def test_a_question_needs_text_pairs_and_a_time_with_a_zone() -> None:
    with pytest.raises(ValueError, match="text"):
        question(text="  ")
    with pytest.raises(ValueError, match="pairs"):
        question(pairs=())
    with pytest.raises(ValueError, match="time zone"):
        question(asked_at=datetime(2026, 12, 7))
    with pytest.raises(ValueError, match="time zone"):
        Answer("a", Reason(text="x"), datetime(2026, 12, 7))
    with pytest.raises(ValueError, match="ids"):
        question(pairs=(1,))
    with pytest.raises(ValueError, match="rule"):
        question(rule=1)


def test_an_answer_line_needs_its_reason() -> None:
    record = json.loads(entry_to_line(Answer(question().id, Reason(text="x"), WHEN)))
    del record["reason"]
    with pytest.raises(QuestionFormatError, match="reason"):
        entry_from_line(json.dumps(record))


def test_an_edit_breaks_a_rule_where_the_after_has_what_the_before_didnt() -> None:
    voice = voice_of(RULES)
    found = broken_rules(voice, "We use it.", "We leverage it, so it works.")
    assert [(finding.rule, finding.found) for finding in found] == [
        ("Banned Words", "leverage"),
        ("Banned Words", "so"),
    ]
    assert broken_rules(voice, "We leverage it.", "We really leverage it.") == []
    twice = broken_rules(voice, "It leverages.", "Leverage it, leverage it.")
    assert [finding.found for finding in twice] == ["leverage"]
    assert broken_rules(voice, "It leverages.", "Leverage it.") == []
    assert broken_rules(voice, "We leverage it.", "We use it.") == []
