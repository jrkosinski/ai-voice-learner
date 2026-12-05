"""The pair: a correction as a before and an after, and its line in pairs.jsonl."""

import copy
import json
import pickle
from datetime import UTC, datetime, timedelta, timezone

import pytest
from hypothesis import given
from hypothesis import strategies as st

from voice_learner.core.pairs import (
    FORMAT_VERSION,
    Channel,
    Pair,
    PairFormatError,
    Reason,
    pair_from_line,
    pair_to_line,
)

WHEN = datetime(2026, 12, 5, 9, 30, tzinfo=UTC)


def make_pair(**changes: object) -> Pair:
    fields: dict[str, object] = {
        "before": "The rollout lands on Monday.",
        "after": "The rollout starts on Monday.",
        "channel": Channel.FILE_EDIT,
        "recorded_at": WHEN,
        "context": {"document": "plan.md"},
        "reason": Reason(text="things don't land", tags=frozenset({"word-choice"})),
    }
    fields.update(changes)
    return Pair(**fields)  # type: ignore[arg-type]


# The pair itself.


def test_a_pair_keeps_what_it_was_given() -> None:
    pair = make_pair()
    assert pair.before == "The rollout lands on Monday."
    assert pair.after == "The rollout starts on Monday."
    assert pair.channel is Channel.FILE_EDIT
    assert pair.context == {"document": "plan.md"}
    assert pair.reason == Reason(text="things don't land", tags=frozenset({"word-choice"}))


def test_a_pair_cant_be_changed() -> None:
    pair = make_pair()
    with pytest.raises(AttributeError):
        pair.after = "something else"  # type: ignore[misc]


def test_a_pairs_context_cant_be_changed() -> None:
    with pytest.raises(TypeError):
        make_pair().context["document"] = "other.md"  # type: ignore[index]


def test_a_pair_can_be_hashed_pickled_and_copied() -> None:
    pair = make_pair()
    assert hash(pair) == hash(make_pair())
    assert pickle.loads(pickle.dumps(pair)) == pair
    assert copy.deepcopy(pair) == pair


def test_a_pair_with_no_change_is_refused() -> None:
    with pytest.raises(ValueError, match="same"):
        make_pair(after="The rollout lands on Monday.")


@pytest.mark.parametrize(("before", "after"), [("", "A sentence added."), ("A sentence cut.", "")])
def test_an_insertion_or_a_cut_is_a_pair(before: str, after: str) -> None:
    assert make_pair(before=before, after=after).after == after


@pytest.mark.parametrize("field", ["before", "after"])
def test_before_and_after_must_be_text(field: str) -> None:
    with pytest.raises(ValueError, match="text"):
        make_pair(**{field: 3})


@pytest.mark.parametrize(
    "change",
    [
        {"before": "half an emoji \ud83d"},
        {"after": "\udcff"},
        {"context": {"document": "\ud800"}},
        {"context": {"\ud800": "plan.md"}},
    ],
)
def test_text_that_isnt_valid_unicode_is_refused(change: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="Unicode"):
        make_pair(**change)


def test_a_time_with_no_zone_is_refused() -> None:
    with pytest.raises(ValueError, match="time zone"):
        make_pair(recorded_at=datetime(2026, 12, 5, 9, 30))


def test_a_time_that_isnt_a_datetime_is_refused() -> None:
    with pytest.raises(ValueError, match="datetime"):
        make_pair(recorded_at="2026-12-05T09:30:00+00:00")


def test_a_time_beyond_the_calendar_in_utc_is_refused() -> None:
    with pytest.raises(ValueError, match="out of range"):
        make_pair(recorded_at=datetime(1, 1, 1, tzinfo=timezone(timedelta(hours=1))))


def test_the_time_is_kept_in_utc() -> None:
    bangkok = timezone(timedelta(hours=7))
    pair = make_pair(recorded_at=datetime(2026, 12, 5, 16, 30, tzinfo=bangkok))
    assert pair.recorded_at == WHEN
    assert pair.recorded_at.tzinfo is UTC


@pytest.mark.parametrize("context", [{"": "plan.md"}, {"document": 7}, {3: "plan.md"}])
def test_context_must_map_names_to_text(context: dict[object, object]) -> None:
    with pytest.raises(ValueError, match="context"):
        make_pair(context=context)


def test_context_shows_its_items() -> None:
    assert repr(make_pair().context) == "Context({'document': 'plan.md'})"


def test_context_can_be_left_out() -> None:
    assert make_pair(context={}).context == {}


def test_the_reason_can_be_left_out() -> None:
    assert make_pair(reason=None).reason is None


# The reason.


def test_an_empty_reason_is_refused() -> None:
    with pytest.raises(ValueError, match="reason"):
        Reason()
    with pytest.raises(ValueError, match="reason"):
        Reason(text="   ")


@pytest.mark.parametrize(
    "tag", ["", "Tone", "word choice", "-tone", "tone-", "word--choice", "tone!", 3]
)
def test_a_badly_formed_tag_is_refused(tag: object) -> None:
    with pytest.raises(ValueError, match="tag"):
        Reason(tags=frozenset({tag}))  # type: ignore[arg-type]


def test_one_string_of_tags_is_refused() -> None:
    with pytest.raises(ValueError, match="tags"):
        Reason(tags="tone")  # type: ignore[arg-type]


@pytest.mark.parametrize("text", [3, "\ud83d"])
def test_reason_text_must_be_valid_text(text: object) -> None:
    with pytest.raises(ValueError, match="reason text"):
        Reason(text=text)  # type: ignore[arg-type]


def test_a_reason_can_be_tags_alone_or_text_alone() -> None:
    assert Reason(tags=frozenset({"tone", "this-once", "word-choice"})).text is None
    assert Reason(text="too stiff").tags == frozenset()


def test_the_reasons_text_is_trimmed() -> None:
    assert Reason(text="  too stiff \n").text == "too stiff"


# The id.


def test_the_id_comes_from_the_content() -> None:
    assert make_pair().id == make_pair().id
    assert len(make_pair().id) == 16


def test_the_same_correction_recorded_at_two_times_has_one_id() -> None:
    assert make_pair(recorded_at=WHEN + timedelta(days=1)).id == make_pair().id


@pytest.mark.parametrize(
    "change",
    [
        {"before": "The rollout lands on Tuesday."},
        {"after": "The rollout begins on Monday."},
        {"channel": Channel.INSTRUCTION},
        {"context": {"document": "notes.md"}},
        {"reason": None},
        {"reason": Reason(text="things don't land")},
    ],
)
def test_any_change_to_the_correction_changes_the_id(change: dict[str, object]) -> None:
    assert make_pair(**change).id != make_pair().id


def test_the_order_of_context_and_tags_doesnt_change_the_id() -> None:
    one = make_pair(
        context={"document": "plan.md", "audience": "board"},
        reason=Reason(tags=frozenset({"tone", "audience"})),
    )
    two = make_pair(
        context={"audience": "board", "document": "plan.md"},
        reason=Reason(tags=frozenset({"audience", "tone"})),
    )
    assert one.id == two.id


# The line in pairs.jsonl.


def test_a_line_is_one_json_object_on_one_line() -> None:
    line = pair_to_line(make_pair(before="One\nTwo", after="One.\n\nTwo."))
    assert "\n" not in line
    record = json.loads(line)
    assert record["v"] == FORMAT_VERSION
    assert record["id"] == make_pair(before="One\nTwo", after="One.\n\nTwo.").id


def test_a_line_reads_back_as_the_same_pair() -> None:
    pair = make_pair()
    assert pair_from_line(pair_to_line(pair)) == pair


def test_a_line_keeps_text_readable() -> None:
    line = pair_to_line(make_pair(before="naïve café", after="naive cafe"))
    assert "naïve café" in line


def line_with(**changes: object) -> str:
    record = json.loads(pair_to_line(make_pair()))
    for key, value in changes.items():
        if value is None:
            record.pop(key, None)
        else:
            record[key] = value
    return json.dumps(record)


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("not json", "JSON"),
        ("[1, 2]", "object"),
        ("[" * 100_000, "JSON"),
        ('{"v": ' + "1" * 5000 + "}", "JSON"),
        (line_with(v=None), "version"),
        (line_with(v=2), "version"),
        (line_with(v=True), "version"),
        (line_with(v=1.0), "version"),
        (line_with(extra="field"), "extra"),
        (line_with(after=None), "after"),
        (line_with(after=3), "after"),
        (line_with(channel="telepathy"), "channel"),
        (line_with(recorded_at="yesterday"), "recorded_at"),
        (line_with(recorded_at="2026-12-05T09:30:00"), "time zone"),
        (line_with(recorded_at="0001-01-01T00:00:00+01:00"), "out of range"),
        (line_with(context=["document"]), "context"),
        (line_with(reason={"text": "x", "mood": "bad"}), "reason"),
        (line_with(reason={"tags": "tone"}), "tags"),
        (line_with(reason="too stiff"), "reason"),
        (line_with(reason={"text": 3}), "reason text"),
        (line_with(before="\ud800 lone"), "Unicode"),
        (line_with(before="The rollout lands on Tuesday."), "id"),
    ],
    ids=[
        "not json",
        "not an object",
        "nested too deep",
        "a number too long",
        "no version",
        "a newer version",
        "a version that's a boolean",
        "a version that's a float",
        "an unknown field",
        "a missing field",
        "a field of the wrong type",
        "an unknown channel",
        "an unreadable time",
        "a time with no zone",
        "a time beyond the calendar in utc",
        "context that isn't an object",
        "an unknown field in the reason",
        "tags that aren't a list",
        "a reason that isn't an object",
        "reason text that isn't text",
        "a lone surrogate",
        "text edited by hand",
    ],
)
def test_a_bad_line_is_refused_with_the_reason(line: str, message: str) -> None:
    with pytest.raises(PairFormatError, match=message):
        pair_from_line(line)


# Any pair survives the trip through a line.

texts = st.text(max_size=200)
names = st.text(
    alphabet=st.characters(categories=["Ll", "Lu", "Nd"], max_codepoint=0x2FF), min_size=1
)
tags = st.from_regex(r"[a-z][a-z0-9]{0,7}(-[a-z0-9]{1,7}){0,2}", fullmatch=True)
reasons = st.one_of(
    st.none(),
    st.builds(Reason, text=st.text(min_size=1).filter(str.strip), tags=st.frozensets(tags)),
    st.builds(Reason, tags=st.frozensets(tags, min_size=1)),
)
zones = st.sampled_from([UTC, timezone(timedelta(hours=7)), timezone(timedelta(hours=-5))])


@given(
    before=texts,
    after=texts,
    channel=st.sampled_from(Channel),
    recorded_at=st.datetimes(
        min_value=datetime(2, 1, 1), max_value=datetime(9998, 12, 31), timezones=zones
    ),
    context=st.dictionaries(names, texts, max_size=4),
    reason=reasons,
)
def test_any_pair_round_trips(
    before: str,
    after: str,
    channel: Channel,
    recorded_at: datetime,
    context: dict[str, str],
    reason: Reason | None,
) -> None:
    if before == after:
        return
    pair = Pair(
        before=before,
        after=after,
        channel=channel,
        recorded_at=recorded_at,
        context=context,
        reason=reason,
    )
    assert pair_from_line(pair_to_line(pair)) == pair
