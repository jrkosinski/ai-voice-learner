"""Word swaps and cuts: the words a person takes out of drafts, counted across the record."""

from datetime import UTC, datetime, timedelta
from itertools import count

import pytest

from fakes import voice_of
from voice_learner.core.pairs import Channel, Pair, Reason
from voice_learner.core.swaps import Candidate, Run, candidates, runs

WHEN = datetime(2026, 12, 9, 9, 30, tzinfo=UTC)
LATER = datetime(2026, 12, 10, 9, 30, tzinfo=UTC)
BANNED = """\
## 1. Banned Words

```voice
[[banned]]
word = "leverage"
alternatives = "use"
```
"""


LEARNS = count()


def pair(before: str, after: str) -> Pair:
    """An edit recorded in a learn of its own."""
    return Pair(before, after, Channel.FILE_EDIT, WHEN + timedelta(minutes=next(LEARNS)))


def found(*pairs: Pair, rules: str = "", threshold: int = 3) -> list[Candidate]:
    return candidates(voice_of(rules), pairs, threshold=threshold)


# Runs.


def test_the_runs_of_words_changed_are_found_with_whether_they_hold_a_fact() -> None:
    assert runs("We utilize the tool daily", "We use the tool") == [
        Run(("utilize",), ("use",), fact=False),
        Run(("daily",), (), fact=False),
    ]
    assert runs("We use it", "We use it now") == [Run((), ("now",), fact=False)]


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("It ships in 3 weeks.", "It ships in 4 weeks."),
        ("Ask Sam about it.", "Ask Priya about it."),
        ("Run `make` first.", "Run `just` first."),
        ("See https://a.example for more.", "See https://b.example for more."),
        ("Mail Acme Corp today.", "Mail today."),
    ],
)
def test_a_run_that_holds_a_fact_says_so(before: str, after: str) -> None:
    assert any(run.fact for run in runs(before, after))


def test_a_run_of_writing_holds_no_fact() -> None:
    assert not any(run.fact for run in runs("It genuinely works.", "It works."))


# Candidates.


def test_a_word_swapped_the_same_way_often_enough_is_a_candidate() -> None:
    edits = [
        pair("We utilize the tool.", "We use the tool."),
        pair("Then utilize it, and stop.", "Then use it, and stop."),
        pair("They utilize every part.", "They employ every part."),
    ]
    (candidate,) = found(*edits)
    assert candidate == Candidate(
        phrase="utilize",
        taken_out=3,
        swapped_for=(("use", 2), ("employ", 1)),
        cut=0,
        put_back=0,
        rule=None,
        written="utilize",
    )
    assert candidate.net == 3
    assert found(*edits[:2]) == []


def test_a_word_put_back_counts_against_taking_it_out() -> None:
    edits = [pair(f"We utilize part {n}.", f"We use part {n}.") for n in "abc"]
    back = pair("We use the rest.", "We utilize the rest.")
    assert found(*edits, back) == []
    assert found(*edits, back, threshold=2)[0].put_back == 1


def test_a_word_cut_often_enough_is_a_candidate() -> None:
    edits = [pair(f"It really works, {n}.", f"It works, {n}.") for n in ("a", "b", "c")]
    assert found(*edits) == [
        Candidate("really", 3, (), cut=3, put_back=0, rule=None, written="really")
    ]


def test_a_cut_of_common_words_alone_is_no_candidate() -> None:
    edits = [pair(f"It is the best {n}.", f"It is best {n}.") for n in ("a", "b", "c")]
    assert found(*edits) == []


def test_a_swap_of_common_words_alone_is_no_candidate() -> None:
    edits = [pair(f"We fix the bug {n}.", f"We fix a bug {n}.") for n in "abc"]
    assert found(*edits) == []


def test_a_swap_or_cut_holding_a_fact_is_left_out() -> None:
    edits = [pair(f"It ships in March, {n}.", f"It ships in April, {n}.") for n in "abc"]
    edits += [pair(f"It ships in {n} weeks.", f"It ships in {n + 1} weeks.") for n in range(3)]
    assert found(*edits) == []


def test_a_change_longer_than_a_phrase_is_a_rewrite_and_left_out() -> None:
    long = "at this point in time"
    edits = [pair(f"We ship {long}, {n}.", f"We ship now, {n}.") for n in "abc"]
    assert found(*edits) == []


def test_punctuation_doesnt_make_another_word() -> None:
    edits = [
        pair("Use what we utilize.", "Use what we use."),
        pair("We utilize, then stop.", "We use, then stop."),
        pair("They utilize everything.", "They use everything."),
        pair("It works.", "It works!"),
    ]
    assert found(*edits)[0].swapped_for == (("use", 3),)


def test_one_edit_recorded_twice_counts_once() -> None:
    edit = pair("We utilize it.", "We use it.")
    again = Pair(edit.before, edit.after, Channel.BEFORE_AFTER, LATER, {"commit": "abc"})
    assert found(edit, again, edit, threshold=2) == []


def test_paragraphs_added_or_cut_whole_arent_swaps() -> None:
    edits = [pair("", "We use it."), pair("We utilize it.", "")] * 3
    assert found(*edits) == []


def test_a_word_banned_already_is_a_candidate_only_for_alternatives_its_rule_lacks() -> None:
    known = [pair(f"We leverage {n}.", f"We use {n}.") for n in "abc"]
    assert found(*known, rules=BANNED) == []
    new = [pair(f"We leverage {n}.", f"We apply {n}.") for n in "def"]
    (candidate,) = found(*known, *new, rules=BANNED)
    assert (candidate.phrase, candidate.swapped_for, candidate.rule) == (
        "leverage",
        (("apply", 3),),
        "Banned Words",
    )


def test_candidates_come_most_taken_out_first() -> None:
    edits = [pair(f"It really works, {n}.", f"It works, {n}.") for n in "abcd"]
    edits += [pair(f"We utilize {n}.", f"We use {n}.") for n in "abc"]
    assert [candidate.phrase for candidate in found(*edits)] == ["really", "utilize"]


def test_a_phrase_that_holds_a_banned_word_isnt_banned_whole() -> None:
    edits = [pair(f"We leverage fully {n}.", f"We go {n}.") for n in "abc"]
    (candidate,) = found(*edits, rules=BANNED)
    assert (candidate.phrase, candidate.rule) == ("leverage fully", None)


def test_a_swap_made_across_one_learn_counts_once() -> None:
    renamed = [
        Pair(f"The project {n} works.", f"The subject {n} works.", Channel.FILE_EDIT, WHEN)
        for n in "abc"
    ]
    assert found(*renamed) == []
    assert found(*renamed, threshold=1)[0].swapped_for == (("subject", 1),)


def test_dashes_arent_words() -> None:
    edits = [pair(f"The criteria -- {n} -- hold.", f"The criteria {n} hold.") for n in "abc"]
    assert found(*edits) == []


# Runs lined up as words, without case or punctuation.


def test_runs_can_line_up_words_without_their_case_or_punctuation() -> None:
    assert runs("We use it daily.", "We use it.", words=True) == [Run(("daily.",), (), fact=False)]
    assert runs("So, we ship.", "We ship.", words=True) == [Run(("So,",), (), fact=False)]
    assert runs("We -- ship.", "We ship.", words=True) == []


def test_a_cut_beside_a_change_of_punctuation_is_the_cut_alone() -> None:
    edits = [pair(f"We use it daily, {n}.", f"We use it, {n}.") for n in "abc"]
    edits += [pair(f"So, we ship it {n}.", f"We ship it {n}.") for n in "abc"]
    assert [(c.phrase, c.cut) for c in found(*edits)] == [("daily", 3)]


# A word banned already.

CHECKED = """\
## 1. Banned Words

```voice
[[banned]]
word = "leverage"
alternatives = "use"

[[banned]]
word = "e.g."
alternatives = "for example"

[[banned]]
pattern = "Moreover"
```
"""


def test_a_banned_word_cut_isnt_offered_and_an_alternative_needs_the_threshold_itself() -> None:
    cuts = [pair(f"We ship, leverage {n}.", f"We ship {n}.") for n in "abc"]
    once = pair("We leverage x.", "We apply x.")
    assert found(*cuts, once, rules=CHECKED) == []
    more = [pair(f"We leverage {n}.", f"We apply {n}.") for n in "def"]
    (candidate,) = found(*cuts, *more, rules=CHECKED)
    assert (candidate.swapped_for, candidate.cut, candidate.rule) == (
        (("apply", 3),),
        0,
        "Banned Words",
    )


def test_a_banned_word_with_punctuation_or_a_cased_pattern_is_known() -> None:
    edits = [pair(f"See this, e.g. {n}.", f"See this, for example {n}.") for n in "abc"]
    edits += [pair(f"It works. Moreover, {n} holds.", f"It works. {n} holds.") for n in "abc"]
    assert found(*edits, rules=CHECKED) == []


# Learns.


def test_a_phrase_taken_out_several_ways_in_one_learn_counts_once() -> None:
    one = [
        Pair(f"We utilize {n}.", f"We {new} {n}.", Channel.FILE_EDIT, WHEN)
        for n, new in zip("abc", ("use", "employ", "apply"), strict=True)
    ]
    assert found(*one) == []


def test_learns_apart_are_told_apart_by_their_reason_and_channel() -> None:
    edits = [
        Pair("We utilize a.", "We use a.", Channel.FILE_EDIT, WHEN),
        Pair("We utilize b.", "We use b.", Channel.BEFORE_AFTER, WHEN),
        Pair("We utilize c.", "We use c.", Channel.FILE_EDIT, WHEN, reason=Reason(text="plainer")),
    ]
    assert found(*edits)[0].taken_out == 3


def test_writing_a_phrase_anywhere_puts_it_back() -> None:
    cuts = [pair(f"It really works, {n}.", f"It works, {n}.") for n in "abc"]
    added = pair("", "It really is fine.")
    inside = pair("We ship it.", "We ship it really well today, honestly.")
    assert found(*cuts, added) == []
    assert found(*cuts, inside) == []
    assert found(*cuts, added, inside, threshold=1)[0].put_back == 2


def test_candidates_come_highest_net_first() -> None:
    cuts = [pair(f"It really works, {n}.", f"It works, {n}.") for n in "abcdef"]
    back = [pair(f"It works {n}.", f"It really works {n}.") for n in "ghij"]
    swaps = [pair(f"We utilize {n}.", f"We use {n}.") for n in "abc"]
    assert [candidate.phrase for candidate in found(*cuts, *back, *swaps, threshold=2)] == [
        "utilize",
        "really",
    ]
