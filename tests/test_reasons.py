"""Reading a reason: tags settled by code, words read by the model, a stated rule added."""

import json
from datetime import UTC, datetime

import pytest

from fakes import FakeModel, voice_of
from voice_learner.core.documents import Banned, RuleData
from voice_learner.core.pairs import Reason
from voice_learner.core.reasons import Reading, ReadingError, read_reason
from voice_learner.core.voice import Settings
from voice_learner.ports.model import Completion, ModelUnavailableError, Usage

WHEN = datetime(2026, 12, 7, 9, 30, tzinfo=UTC)
RULES = """\
# Writing Style

## 1. Fewer Words

Say the thing.

```voice
[[banned]]
word = "genuinely"
```
"""
EDITS = [("We will genuinely leverage it.", "We use it."), ("It reports weekly.", "")]


def answer(**data: object) -> str:
    return json.dumps(data)


def read(
    reason: Reason, model: FakeModel | None, *, rules: str = RULES, **kwargs: object
) -> object:
    return read_reason(reason, EDITS, voice=voice_of(rules), model=model, now=WHEN, **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("tag", ["this-once", "fact"])
def test_a_one_off_tag_settles_it_without_the_model(tag: str) -> None:
    model = FakeModel()
    taken = read(Reason(text="always do this", tags=frozenset({tag})), model)
    assert (taken.reading, taken.by_model, model.calls) == (Reading.ONE_OFF, False, [])  # type: ignore[attr-defined]


def test_tags_alone_are_a_note_the_model_isnt_asked_about() -> None:
    model = FakeModel()
    taken = read(Reason(tags=frozenset({"tone"})), model)
    assert (taken.reading, taken.by_model, model.calls) == (Reading.NOTE, False, [])  # type: ignore[attr-defined]


def test_words_go_unread_with_no_model_or_with_reading_switched_off() -> None:
    reason = Reason(text="always lead with the answer")
    assert read(reason, None).by_model is False  # type: ignore[attr-defined]
    model = FakeModel()
    off = voice_of(RULES, settings=Settings(name="mine", read_reasons=False))
    taken = read_reason(reason, EDITS, voice=off, model=model, now=WHEN)
    assert (taken.reading, taken.by_model, model.calls) == (Reading.NOTE, False, [])


@pytest.mark.parametrize("reading", ["one-off", "note"])
def test_the_model_reads_words_as_a_one_off_or_a_note(reading: str) -> None:
    taken = read(Reason(text="the client asked"), FakeModel(answers=[answer(reading=reading)]))
    assert (taken.reading, taken.by_model, taken.rules) == (Reading(reading), True, None)  # type: ignore[attr-defined]


def test_the_model_is_shown_the_reason_the_edits_and_the_rules_without_their_data() -> None:
    model = FakeModel(answers=[answer(reading="note")])
    read(Reason(text="too stiff", tags=frozenset({"tone"})), model)
    system, prompt = model.calls[0]
    assert "JSON" in system
    assert "too stiff" in prompt
    assert "tone" in prompt
    assert "We will genuinely leverage it." in prompt
    assert "We use it." in prompt
    assert "cut" in prompt
    assert "Say the thing." in prompt
    assert "[[banned]]" not in prompt
    assert '{"reading": "unclear", "question": ...}' in prompt
    assert "{{" not in prompt
    assert '"against"' not in prompt


def test_a_stated_rule_is_added_in_the_persons_words_with_the_date() -> None:
    reply = answer(
        reading="rule",
        title="Plain Verbs",
        rule="Never say leverage; say use.",
        restates=None,
        banned=[{"word": "leverage", "alternatives": ["use"]}],
    )
    taken = read(Reason(text="never say leverage"), FakeModel(answers=[reply]))
    assert (taken.reading, taken.rule) == (Reading.RULE, "Plain Verbs")  # type: ignore[attr-defined]
    rules = taken.rules  # type: ignore[attr-defined]
    section = rules.section("Plain Verbs")
    assert section.number == 2
    assert "Never say leverage; say use.\n\nStated 2026-12-07.\n" in section.text
    assert section.data == RuleData(banned=(Banned(words=("leverage",), alternatives=("use",)),))
    assert rules.source == RULES


def test_a_stated_rule_with_nothing_to_ban_is_text_alone() -> None:
    reply = answer(reading="rule", title="Lead With the Answer", rule="Lead with it.")
    taken = read(Reason(text="always lead with the answer"), FakeModel(answers=[reply]))
    assert taken.rules.section("Lead With the Answer").data == RuleData()  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    "reply",
    [
        answer(reading="rule", title="Shorter", rule="Fewer words.", restates="Fewer Words"),
        answer(reading="rule", title="Fewer Words", rule="Fewer words."),
    ],
)
def test_a_rule_the_voice_has_already_is_named_and_not_added_again(reply: str) -> None:
    taken = read(Reason(text="cut the filler, always"), FakeModel(answers=[reply]))
    assert (taken.reading, taken.rule, taken.rules) == (Reading.RULE, "Fewer Words", None)  # type: ignore[attr-defined]


def test_an_unclear_reason_comes_back_with_the_question_to_ask() -> None:
    reply = answer(reading="unclear", question="Is that for this client only, or always?")
    taken = read(Reason(text="the client prefers it"), FakeModel(answers=[reply]))
    assert (taken.reading, taken.question) == (  # type: ignore[attr-defined]
        Reading.UNCLEAR,
        "Is that for this client only, or always?",
    )


def test_an_answer_is_read_with_its_question_and_unclear_is_a_note() -> None:
    model = FakeModel(answers=[answer(reading="unclear", question="Still?")])
    taken = read(Reason(text="sometimes"), model, asked="For the board only, or always?")
    assert taken.reading is Reading.NOTE  # type: ignore[attr-defined]
    prompt = model.calls[0][1]
    assert '"unclear"' not in prompt
    assert "For the board only, or always?" in prompt
    assert "This is the answer" in prompt


def test_a_fenced_reply_is_read() -> None:
    reply = "```json\n" + answer(reading="one-off") + "\n```"
    assert read(Reason(text="typo"), FakeModel(answers=[reply])).reading is Reading.ONE_OFF  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        ("not json", "JSON"),
        ("[1, 2]", "object"),
        (answer(reading="maybe"), "maybe"),
        (answer(reading="unclear"), "question"),
        (answer(reading="unclear", question="  "), "question"),
        (answer(reading="rule", rule="No title."), "title"),
        (answer(reading="rule", title="T"), "rule"),
        (answer(reading="rule", title="T", rule="R", restates=3), "restates"),
        (answer(reading="rule", title="T", rule="R", banned="leverage"), "banned"),
        (answer(reading="rule", title="T", rule="R", banned=["leverage"]), "object"),
        (answer(reading="rule", title="T", rule="R", banned=[{"word": ""}]), "word"),
        (answer(reading="rule", title="T", rule="R", banned=[{"word": "x", "why": 1}]), "why"),
        (
            answer(reading="rule", title="T", rule="R", banned=[{"word": "x", "alternatives": 2}]),
            "alternatives",
        ),
        (
            answer(
                reading="rule", title="T", rule="R", banned=[{"word": "x", "alternatives": [1]}]
            ),
            "list of text",
        ),
        (answer(reading="rule", title="Two\nLines", rule="R"), "section"),
        (answer(reading="rule", title="12.", rule="R"), "title"),
        (answer(reading="against"), "against"),
        (answer(reading="unclear", question="Once \ud83d or always?"), "Unicode"),
        (answer(reading="rule", title="Plain \ud83d", rule="R"), "Unicode"),
        (answer(reading="rule", title="T", rule="R", banned=[{"word": "x\ud83d"}]), "Unicode"),
        (answer(reading="rule", title="T", rule="R\n\n## Another\n\nRule."), "section"),
    ],
)
def test_a_reply_that_cant_be_used_is_a_reading_error_with_what_it_used(
    reply: str, message: str
) -> None:
    with pytest.raises(ReadingError, match=message):
        read(Reason(text="always"), FakeModel(answers=[reply]))


def test_a_model_that_fails_is_a_reading_error_with_what_it_used() -> None:
    class Down:
        def complete(self, **_kwargs: str) -> Completion:
            raise ModelUnavailableError("overloaded", usage=Usage(input_tokens=9))

    with pytest.raises(ReadingError, match="overloaded") as raised:
        read_reason(Reason(text="always"), EDITS, voice=voice_of(RULES), model=Down(), now=WHEN)
    assert raised.value.usage == Usage(input_tokens=9)


def test_a_reading_keeps_what_the_model_used() -> None:
    class Counted:
        def complete(self, **_kwargs: str) -> Completion:
            return Completion(answer(reading="note"), Usage(input_tokens=5, output_tokens=2), "m")

    taken = read_reason(Reason(text="x"), EDITS, voice=voice_of(), model=Counted(), now=WHEN)
    assert taken.usage == Usage(input_tokens=5, output_tokens=2)


def test_many_edits_are_shown_up_to_a_limit() -> None:
    model = FakeModel(answers=[answer(reading="note")])
    edits = [(f"Before {n}.", f"After {n}.") for n in range(30)]
    read_reason(Reason(text="x"), edits, voice=voice_of(), model=model, now=WHEN)
    prompt = model.calls[0][1]
    assert "Before 19." in prompt
    assert "Before 20." not in prompt
    assert "10 more" in prompt


@pytest.mark.parametrize("named", ["1. Fewer Words", "fewer words", "## 1. FEWER WORDS"])
def test_a_rule_the_voice_has_is_found_by_its_title_in_any_form(named: str) -> None:
    for reply in (
        answer(reading="rule", title="Shorter", rule="Fewer.", restates=named),
        answer(reading="rule", title=named, rule="Fewer."),
    ):
        taken = read(Reason(text="cut it, always"), FakeModel(answers=[reply]))
        assert (taken.rule, taken.rules, taken.added) == ("Fewer Words", None, False)  # type: ignore[attr-defined]


def test_null_lists_are_empty() -> None:
    reply = answer(
        reading="rule",
        title="Plain",
        rule="Plain words.",
        restates=None,
        banned=[{"word": "leverage", "alternatives": None}],
    )
    taken = read(Reason(text="always"), FakeModel(answers=[reply]))
    assert taken.rules.section("Plain").data.banned == (Banned(words=("leverage",)),)  # type: ignore[attr-defined]
    reply = answer(reading="rule", title="Plainer", rule="Plain words.", banned=None)
    assert read(Reason(text="always"), FakeModel(answers=[reply])).added is True  # type: ignore[attr-defined]


def test_a_rule_the_voice_has_gains_the_words_the_reason_bans() -> None:
    reply = answer(
        reading="rule",
        title="Fewer Words",
        rule="R",
        banned=[{"word": "Genuinely"}, {"word": "leverage", "alternatives": ["use"]}],
    )
    taken = read(Reason(text="never say leverage"), FakeModel(answers=[reply]))
    assert (taken.rule, taken.added) == ("Fewer Words", False)  # type: ignore[attr-defined]
    assert taken.rules.section("Fewer Words").data.banned == (  # type: ignore[attr-defined]
        Banned(words=("genuinely",)),
        Banned(words=("leverage",), alternatives=("use",)),
    )


def test_a_numbered_title_from_the_model_isnt_numbered_twice() -> None:
    reply = answer(reading="rule", title="7. Plain Verbs", rule="Say it.")
    taken = read(Reason(text="always"), FakeModel(answers=[reply]))
    assert "## 2. Plain Verbs\n" in taken.rules.render()  # type: ignore[attr-defined]


def test_rules_ending_in_open_code_are_named_as_the_trouble() -> None:
    reply = answer(reading="rule", title="Plain Verbs", rule="Say it.")
    with pytest.raises(ReadingError, match=r"WritingStyle\.md ends inside a code block"):
        read(Reason(text="always"), FakeModel(answers=[reply]), rules="## 1. A\n\n```\nopen\n")


def test_an_answer_about_a_broken_rule_can_count_against_it() -> None:
    model = FakeModel(answers=[answer(reading="against")])
    taken = read(
        Reason(text="genuinely is fine"),
        model,
        asked="Was that this once, or is the rule wrong?",
        broken="Fewer Words",
    )
    assert (taken.reading, taken.rule) == (Reading.AGAINST, "Fewer Words")  # type: ignore[attr-defined]
    assert taken.rules.section("Fewer Words").data.evidence.against == 1  # type: ignore[attr-defined]
    assert '"against"' in model.calls[0][1]
    assert '"Fewer Words"' in model.calls[0][1]


def test_an_answer_against_a_rule_since_gone_changes_nothing() -> None:
    taken = read(
        Reason(text="wrong"),
        FakeModel(answers=[answer(reading="against")]),
        asked="Is the rule wrong?",
        broken="Gone Rule",
    )
    assert (taken.reading, taken.rule, taken.rules) == (Reading.AGAINST, None, None)  # type: ignore[attr-defined]
