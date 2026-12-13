"""Word swaps and cuts: the words a person takes out of drafts, counted across the record."""

import random
from collections import Counter
from datetime import UTC, datetime, timedelta
from itertools import count

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from fakes import voice_of
from voice_learner.core.pairs import Channel, Pair, Reason
from voice_learner.core.swaps import (
    COMMON,
    LONGEST,
    Candidate,
    Run,
    bare_words,
    candidates,
    runs,
    taken_out,
)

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


def pair_at(before: str, after: str, learn: int) -> Pair:
    """An edit in the learn numbered `learn`, a day apart."""
    return Pair(before, after, Channel.FILE_EDIT, WHEN + timedelta(days=learn))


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


def test_an_edit_in_two_learns_counts_in_the_earliest_whatever_the_order() -> None:
    first = Pair("We utilize it.", "We use it.", Channel.FILE_EDIT, WHEN)
    edit = Pair("Use the utilize part.", "Use the part.", Channel.FILE_EDIT, WHEN)
    again = Pair(edit.before, edit.after, Channel.FILE_EDIT, LATER)
    assert taken_out([again, first, edit])["utilize"] == 1
    assert taken_out([first, edit, again])["utilize"] == 1


def test_a_phrase_is_kept_as_written_in_its_learns_first_edit() -> None:
    edits = []
    for learn, tag in enumerate(("alpha", "beta", "gamma")):
        edits += [
            pair_at(f"Zed is really very good {tag}.", f"Zed is good {tag}.", learn),
            pair_at(f"Also really, very nice {tag}.", f"Also nice {tag}.", learn),
        ]
    assert [candidate.written for candidate in found(*edits)] == ["really very"]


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


def test_what_a_rule_says_to_write_instead_isnt_a_candidate_whatever_its_case() -> None:
    back = [pair(f"We use {n}.", f"We leverage {n}.") for n in "abc"]
    assert found(*back, rules=BANNED) == []
    assert found(*back, rules=BANNED.replace('"use"', '"Use"')) == []
    assert [candidate.phrase for candidate in found(*back)] == ["use"]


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


# Properties: what holds for any record.

# Words a draft might hold: plain ones, common ones, a name, a number, code, punctuation, a dash.
vocabulary = [
    "utilize",
    "use",
    "leverage",
    "employ",
    "genuinely",
    "really",
    "ship",
    "deliver",
    "plan",
    "the",
    "of",
    "it",
    "so",
    "we",
    "Sam",
    "3",
    "`x`",
    "-",
    "plan.",
    "Plan",
    "We",
    "really,",
]
written = st.lists(st.sampled_from(vocabulary), min_size=1, max_size=12).map(" ".join)
edits = st.tuples(written, written).filter(lambda texts: texts[0] != texts[1])
plain = st.sampled_from(["utilize", "leverage", "employ", "genuinely", "deliver", "roadmap"])
learns = st.integers(0, 5)
# Words that tell one learn's edit from another's: the same edit in two learns is one edit.
TAGS = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta")


# The first learns share a time, each told from the first by its channel, context or reason.
SHARED: tuple[tuple[Channel, dict[str, str], Reason | None], ...] = (
    (Channel.FILE_EDIT, {}, None),
    (Channel.BEFORE_AFTER, {}, None),
    (Channel.FILE_EDIT, {"document": "b.md"}, None),
    (Channel.FILE_EDIT, {}, Reason(tags=frozenset({"tone"}))),
)


def recorded(before: str, after: str, learn: int) -> Pair:
    """An edit in the learn numbered `learn`: the first few at one time, the rest a minute apart."""
    if learn < len(SHARED):
        channel, context, reason = SHARED[learn]
        return Pair(before, after, channel, WHEN, context, reason)
    return Pair(before, after, Channel.FILE_EDIT, WHEN + timedelta(minutes=learn))


def learn_of(pair: Pair) -> tuple[object, ...]:
    """What tells one learn from another."""
    return (pair.recorded_at, pair.channel, pair.reason, pair.context)


def drawn(texts: st.SearchStrategy[str]) -> st.SearchStrategy[list[Pair]]:
    """Records drawn from a few edits of these texts, each in any learn, some in several."""
    pairs = st.tuples(texts, texts).filter(lambda pair: pair[0] != pair[1])
    return st.lists(pairs, min_size=1, max_size=4).flatmap(
        lambda pool: st.lists(st.tuples(st.sampled_from(pool), learns), max_size=12).map(
            lambda found: [recorded(before, after, learn) for (before, after), learn in found]
        )
    )


records = drawn(written)
# Few words, short texts: the same word taken out by several edits, in several learns.
crowded = drawn(
    st.lists(st.sampled_from(["utilize", "use", "really", "the"]), min_size=1, max_size=3).map(
        " ".join
    )
)


@given(written)
def test_a_text_against_itself_has_no_runs(text: str) -> None:
    assert runs(text, text) == []
    assert runs(text, text, words=True) == []


@given(written, st.data())
def test_case_and_punctuation_alone_make_no_runs_of_words(text: str, data: st.DataObject) -> None:
    marks = st.sampled_from(["", ",", ".", "!", '"', "*"])
    changed = " ".join(
        data.draw(st.sampled_from([word, word.upper(), word.capitalize()])) + data.draw(marks)
        for word in text.split()
    )
    assert runs(text, changed, words=True) == []


@given(edits)
def test_the_words_outside_the_runs_are_the_same_on_both_sides(texts: tuple[str, str]) -> None:
    before, after = texts
    found = runs(before, after)
    cut = Counter(word for run in found for word in run.before)
    put = Counter(word for run in found for word in run.after)
    assert cut <= Counter(before.split())
    assert put <= Counter(after.split())
    assert Counter(before.split()) - cut == Counter(after.split()) - put


# The order matters only to an edit in two learns beside another taking out the same word: rare
# enough that the default number of examples often misses it.
@settings(max_examples=1000)
@given(crowded, st.randoms(use_true_random=False))
def test_the_counts_dont_depend_on_the_order_the_learns_are_read_in(
    pairs: list[Pair], shuffler: random.Random
) -> None:
    by_learn: dict[tuple[object, ...], list[Pair]] = {}
    for pair in pairs:
        by_learn.setdefault(learn_of(pair), []).append(pair)
    order = list(by_learn)
    shuffler.shuffle(order)
    shuffled = [pair for learn in order for pair in by_learn[learn]]
    assert taken_out(shuffled) == taken_out(pairs)
    assert found(*shuffled, threshold=1) == found(*pairs, threshold=1)


@pytest.mark.parametrize("other", range(1, len(SHARED)), ids=["channel", "context", "reason"])
def test_learns_at_one_time_are_ordered_by_the_rest_of_the_learn(other: int) -> None:
    first = recorded("We utilize it.", "We use it.", 0)
    edit = recorded("Use the utilize part.", "Use the part.", 0)
    again = recorded(edit.before, edit.after, other)
    assert taken_out([again, first, edit]) == taken_out([first, edit, again])


@given(st.one_of(records, crowded))
def test_an_edit_recorded_again_changes_no_count(pairs: list[Pair]) -> None:
    later = [recorded(pair.before, pair.after, 9) for pair in pairs]
    assert taken_out(pairs + pairs) == taken_out(pairs)
    assert taken_out(pairs + later) == taken_out(pairs)
    assert found(*pairs, *pairs, threshold=1) == found(*pairs, threshold=1)
    assert found(*later, *pairs, threshold=1) == found(*pairs, threshold=1)


@given(records)
def test_a_phrase_counted_is_short_and_not_common_words_alone(pairs: list[Pair]) -> None:
    for phrase in taken_out(pairs):
        words = phrase.split()
        assert 1 <= len(words) <= LONGEST
        assert not set(words) <= COMMON
        assert words == list(bare_words(phrase))


@given(records)
def test_a_phrase_holding_a_number_or_code_is_never_counted(pairs: list[Pair]) -> None:
    for phrase in taken_out(pairs):
        assert not any(character.isdigit() or character == "`" for character in phrase)


@given(records)
def test_no_phrase_is_counted_in_more_learns_than_there_are(pairs: list[Pair]) -> None:
    learned = {learn_of(pair) for pair in pairs if pair.before and pair.after}
    assert all(n <= len(learned) for n in taken_out(pairs).values())


@given(records, st.integers(1, 4))
def test_every_candidate_clears_the_threshold_and_a_higher_one_keeps_fewer(
    pairs: list[Pair], threshold: int
) -> None:
    low, high = found(*pairs, threshold=threshold), found(*pairs, threshold=threshold + 1)
    assert all(candidate.net >= threshold for candidate in low)
    assert {c.phrase for c in high} <= {c.phrase for c in low}


@given(plain, plain, st.integers(1, 6), st.data())
def test_a_word_swapped_many_times_in_one_learn_counts_once(
    old: str, new: str, edits_in_it: int, data: st.DataObject
) -> None:
    assume(old != new)
    rest = data.draw(st.lists(written, min_size=edits_in_it, max_size=edits_in_it, unique=True))
    pairs = [recorded(f"{text} we {old} it", f"{text} we {new} it", 0) for text in rest]
    assert taken_out(pairs)[old] == 1


@given(plain, plain, st.integers(1, 6))
def test_a_word_swapped_in_separate_learns_counts_once_in_each(
    old: str, new: str, learned: int
) -> None:
    assume(old != new)
    pairs = [
        recorded(f"we {old} it {TAGS[learn]}", f"we {new} it {TAGS[learn]}", learn)
        for learn in range(learned)
    ]
    assert taken_out(pairs)[old] == learned
    assert [c.phrase for c in found(*pairs, threshold=learned)] == [old]


@given(plain, plain, st.integers(1, 6))
def test_two_words_swapped_at_a_sentences_start_are_read_as_names(
    old: str, new: str, learned: int
) -> None:
    assume(old != new)
    pairs = [
        recorded(
            f"{old.capitalize()} the {TAGS[learn]}.",
            f"{new.capitalize()} the {TAGS[learn]}.",
            learn,
        )
        for learn in range(learned)
    ]
    assert taken_out(pairs) == Counter()


@given(plain, st.integers(1, 6))
def test_a_word_written_in_as_many_learns_as_it_was_taken_out_is_no_candidate(
    old: str, learned: int
) -> None:
    taken = [
        recorded(f"we {old} {TAGS[learn]}", f"we do {TAGS[learn]}", learn)
        for learn in range(learned)
    ]
    kept = [recorded("", f"they {old} {TAGS[learn]}", learned + learn) for learn in range(learned)]
    assert taken_out(taken)[old] == learned
    assert found(*taken, *kept, threshold=1) == []
