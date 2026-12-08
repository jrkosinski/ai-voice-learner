"""Evidence: each rule code can check, borne out or not by the record, counted again each time."""

from datetime import UTC, datetime

from fakes import voice_of
from voice_learner.core.documents import Evidence, parse_rules
from voice_learner.core.evidence import Sample, count, with_counts
from voice_learner.core.pairs import Channel, Pair

WHEN = datetime(2026, 12, 8, 9, 30, tzinfo=UTC)
RULES = """\
## 1. Banned Words

```voice
[[banned]]
word = "genuinely"

[[banned]]
word = ["leverage", "leveraging"]
alternatives = "use"
```

## 2. No So

```voice
[[banned]]
pattern = "\\\\bso\\\\b"
```

## 3. Loose Only

```voice
[[banned]]
description = "an invented everyday moment"
examples = "an ordinary Tuesday"
```

## 4. Prose Only

Say the thing.
"""


def pair(before: str, after: str) -> Pair:
    return Pair(before, after, Channel.FILE_EDIT, WHEN)


def counted(
    *pairs: Pair,
    samples: tuple[Sample, ...] = (),
    decided: dict[tuple[str, str, str], bool] | None = None,
) -> dict[str, Evidence]:
    return count(voice_of(RULES), pairs, samples, decided=decided or {})


def test_only_rules_code_can_check_are_counted() -> None:
    assert set(counted()) == {"Banned Words", "No So"}
    assert counted() == {"Banned Words": Evidence(), "No So": Evidence()}


def test_an_edit_that_takes_out_what_a_rule_bans_counts_for_it() -> None:
    found = counted(pair("It genuinely works.", "It works."))
    assert found["Banned Words"] == Evidence(supporting=1)


def test_an_edit_that_puts_it_in_counts_against_it() -> None:
    found = counted(pair("It works, and here it is.", "It works, so here it is."))
    assert found["No So"] == Evidence(against=1)


def test_one_edit_can_count_both_ways_for_one_rule_and_once_each() -> None:
    found = counted(pair("We genuinely, genuinely use it.", "We leverage it."))
    assert found["Banned Words"] == Evidence(supporting=1, against=1)


def test_an_edit_that_keeps_what_was_there_counts_nothing() -> None:
    found = counted(pair("It genuinely works.", "It genuinely works well."))
    assert found["Banned Words"] == Evidence()


def test_the_forms_of_a_find_are_one_find() -> None:
    found = counted(pair("Genuinely, it works.", "genuinely, it works."))
    assert found["Banned Words"] == Evidence()


def test_a_paragraph_added_is_own_writing_and_a_paragraph_cut_counts_nothing() -> None:
    found = counted(pair("", "We genuinely leverage it."), pair("It genuinely works.", ""))
    assert found["Banned Words"] == Evidence(own=1)


def test_each_paragraph_of_a_sample_that_breaks_a_rule_counts_once() -> None:
    sample = "# Notes\n\nIt genuinely works, genuinely.\n\nIt works.\n\nWe leverage it, so there.\n"
    found = counted(samples=(Sample("notes.md", sample),))
    assert found == {"Banned Words": Evidence(own=2), "No So": Evidence(own=1)}


def test_counts_are_written_into_each_rules_block() -> None:
    rules = parse_rules(RULES)
    counts = {"Banned Words": Evidence(supporting=3, against=1, own=2), "No So": Evidence()}
    written = with_counts(rules, counts)
    assert written.section("Banned Words").data.evidence == counts["Banned Words"]
    assert "evidence = { for = 3, against = 1, own = 2 }" in written.render()
    assert written.section("No So").text == rules.section("No So").text
    assert written.source == rules.source


def test_counts_that_havent_changed_leave_the_rules_as_they_are() -> None:
    rules = parse_rules(RULES)
    assert with_counts(rules, {"Banned Words": Evidence(), "No So": Evidence()}) is rules


def test_an_edit_that_keeps_a_ban_in_another_form_counts_nothing() -> None:
    found = counted(pair("We leverage it.", "We are leveraging it."))
    assert found["Banned Words"] == Evidence()


def test_one_edit_recorded_twice_is_counted_once() -> None:
    first = pair("It genuinely works.", "It works.")
    again = Pair(first.before, first.after, Channel.BEFORE_AFTER, WHEN, {"commit": "abc"})
    assert counted(first, again)["Banned Words"] == Evidence(supporting=1)


def test_a_text_sample_is_read_as_plain_paragraphs_indented_or_not() -> None:
    text = "\tIt genuinely works.\n\n    We genuinely do,\n    and so on.\n"
    found = counted(samples=(Sample("essay.txt", text),))
    assert found == {"Banned Words": Evidence(own=2), "No So": Evidence(own=1)}


def test_quoted_text_isnt_the_persons_own_writing() -> None:
    markdown = "Thanks.\n\n> On Monday Sam wrote:\n> We genuinely want it.\n\nGenuinely, thanks.\n"
    text = "Thanks.\n\n> We genuinely want it.\n> So there.\n"
    found = counted(samples=(Sample("mail.md", markdown), Sample("mail.TXT", text)))
    assert found == {"Banned Words": Evidence(own=1), "No So": Evidence()}


def test_an_answer_about_a_broken_rule_decides_how_its_edit_counts() -> None:
    added = pair("", "It genuinely works.")
    edited = pair("It works.", "It genuinely works.")
    against = {("", added.after, "Banned Words"): True}
    assert counted(added, decided=against)["Banned Words"] == Evidence(against=1)
    stands = {(edited.before, edited.after, "Banned Words"): False}
    assert counted(edited, decided=stands)["Banned Words"] == Evidence()
