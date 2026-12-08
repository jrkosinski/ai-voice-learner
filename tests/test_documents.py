"""A voice's documents: rules and essence as `## ` sections, with a `voice` block of data each."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from voice_learner.core.documents import (
    Banned,
    ClaimData,
    Evidence,
    RuleData,
    VoiceFormatError,
    parse_essence,
    parse_rules,
)

RULES = """\
# Writing Style: Test

How a test document reads.

## 1. Fewer Words

Say the thing.

### Detail at the Reader's Level

Give each fact at the precision the reader can use.

## 2. Banned Words

A short list.

```voice
pinned = true
evidence = { for = 4, against = 1 }

[[banned]]
word = "load-bearing"

[[banned]]
pattern = "\\\\bso\\\\b"
description = "so as a filler"
alternatives = ["cut it", "therefore"]

[[banned]]
description = "a trailing 'X, not Y'"
examples = ["measured, not assumed", "written, not guessed"]
```

## Contractions

Use them.
"""


# Reading.


def test_the_preamble_is_everything_before_the_first_rule() -> None:
    rules = parse_rules(RULES)
    assert rules.preamble == "# Writing Style: Test\n\nHow a test document reads.\n\n"


def test_each_level_two_heading_starts_a_rule_and_subsections_stay_in_it() -> None:
    rules = parse_rules(RULES)
    assert [section.title for section in rules.sections] == [
        "Fewer Words",
        "Banned Words",
        "Contractions",
    ]
    assert "### Detail at the Reader's Level" in rules.section("Fewer Words").text


def test_a_rules_number_is_read_from_its_heading() -> None:
    rules = parse_rules(RULES)
    assert [section.number for section in rules.sections] == [1, 2, None]


def test_a_rule_with_no_block_has_the_default_data() -> None:
    assert parse_rules(RULES).section("Fewer Words").data == RuleData()


def test_a_voice_block_is_read_as_the_rules_data() -> None:
    assert parse_rules(RULES).section("Banned Words").data == RuleData(
        pinned=True,
        banned=(
            Banned(words=("load-bearing",)),
            Banned(
                pattern=r"\bso\b",
                description="so as a filler",
                alternatives=("cut it", "therefore"),
            ),
            Banned(
                description="a trailing 'X, not Y'",
                examples=("measured, not assumed", "written, not guessed"),
            ),
        ),
        evidence=Evidence(supporting=4, against=1),
    )


def test_a_banned_words_forms_can_share_one_entry() -> None:
    text = (
        '## A\n\n```voice\n[[banned]]\nword = ["carry", "carries"]\nalternatives = ["has"]\n```\n'
    )
    assert parse_rules(text).section("A").data.banned == (
        Banned(words=("carry", "carries"), alternatives=("has",)),
    )


def test_a_heading_inside_a_code_block_isnt_a_rule() -> None:
    text = "## Real\n\n````markdown\n## Not a rule\n```voice\npinned = true\n```\n````\n"
    rules = parse_rules(text)
    assert [section.title for section in rules.sections] == ["Real"]
    assert rules.section("Real").data == RuleData()


def test_a_closing_hash_sequence_isnt_part_of_the_title() -> None:
    assert parse_rules("## Fewer Words ##\n").sections[0].title == "Fewer Words"


def test_a_missing_rule_is_a_key_error() -> None:
    with pytest.raises(KeyError, match="Nothing"):
        parse_rules(RULES).section("Nothing")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("## \n", "title"),
        ("## 3. \n", "title"),
        ("## Same\n\n## Same\n", "Same"),
        ("Preamble\n\n```voice\npinned = true\n```\n", "preamble"),
        ("## A\n\n```voice\npinned = true\n```\n\n```voice\npinned = true\n```\n", "two"),
        ("## A\n\n```voice\npinned = true\n", "closed"),
        ("## A\n\n```voice\npinned = \n```\n", "TOML"),
        ("## A\n\n```voice\nmood = 'sunny'\n```\n", "mood"),
        ("## A\n\n```voice\npinned = 'yes'\n```\n", "pinned"),
        ("## A\n\n```voice\n[[banned]]\nword = 3\n```\n", "word"),
        ("## A\n\n```voice\n[[banned]]\ncolour = 'red'\n```\n", "colour"),
        ("## A\n\n```voice\n[[banned]]\n```\n", "banned"),
        ("## A\n\n```voice\n[[banned]]\nword = ''\n```\n", "word"),
        ("## A\n\n```voice\n[[banned]]\npattern = '(unclosed'\n```\n", "pattern"),
        ("## A\n\n```voice\n[[banned]]\nword = 'a'\npattern = 'b'\n```\n", "both"),
        ("## A\n\n```voice\n[[banned]]\ndescription = 'loose'\n```\n", "example"),
        ("## A\n\n```voice\n[[banned]]\nword = 'a'\nalternatives = 3\n```\n", "alternatives"),
        ("## A\n\n```voice\n[[banned]]\nword = 'a'\ndescription = 3\n```\n", "description"),
        ("## A\n\n```voice\nevidence = { for = -1 }\n```\n", "evidence"),
        ("## A\n\n```voice\nevidence = { for = true }\n```\n", "evidence"),
        ("## A\n\n```voice\nevidence = { maybe = 2 }\n```\n", "maybe"),
        ("## A\n\n```voice\nevidence = { own = -2 }\n```\n", "evidence"),
        ("## A\n\n```voice\nbanned = 3\n```\n", "banned"),
        ("## A\n\n```voice\nevidence = 3\n```\n", "evidence"),
        ('## A\n\n```voice\n[[banned]]\nword = "\\ud800"\n```\n', "TOML"),
    ],
    ids=[
        "an empty title",
        "a number with no title",
        "two rules with one title",
        "a block in the preamble",
        "two blocks under one rule",
        "a block never closed",
        "a block that isn't TOML",
        "an unknown key",
        "pinned that isn't true or false",
        "a word that isn't text",
        "an unknown key in a banned entry",
        "an empty banned entry",
        "an empty word",
        "a pattern that doesn't compile",
        "a word and a pattern in one entry",
        "a loose pattern with no example",
        "alternatives that aren't a list",
        "a description that isn't text",
        "negative evidence",
        "evidence that's a boolean",
        "an unknown key in the evidence",
        "a negative count of own writing",
        "banned entries that aren't tables",
        "evidence that isn't a table",
        "a lone surrogate",
    ],
)
def test_a_badly_formed_document_is_refused_with_the_reason(text: str, message: str) -> None:
    with pytest.raises(VoiceFormatError, match=message):
        parse_rules(text)


def test_an_error_in_a_block_names_the_rule() -> None:
    with pytest.raises(VoiceFormatError, match="'Banned Words'"):
        parse_rules("## Banned Words\n\n```voice\nmood = 'sunny'\n```\n")


# Writing back.


def test_a_document_writes_back_exactly_as_it_was_read() -> None:
    assert parse_rules(RULES).render() == RULES


@pytest.mark.parametrize(
    "text",
    ["", "\n", "No rules at all", "## Only\r\nWindows endings\r\n", "## Last\n\nNo final newline"],
)
def test_edge_documents_write_back_exactly(text: str) -> None:
    assert parse_rules(text).render() == text


def test_new_data_replaces_only_the_rules_block() -> None:
    rules = parse_rules(RULES)
    data = RuleData(pinned=True, evidence=Evidence(supporting=5, against=1))
    updated = rules.with_data("Banned Words", data)
    assert updated.section("Banned Words").data == data
    start = RULES.index("pinned = true\nevidence")
    end = RULES.index("```", start)
    assert updated.render() == (
        RULES[:start] + "pinned = true\nevidence = { for = 5, against = 1 }\n" + RULES[end:]
    )


def test_data_for_a_rule_with_no_block_adds_one_at_the_end_of_the_rule() -> None:
    updated = parse_rules(RULES).with_data("Fewer Words", RuleData(pinned=True))
    text = updated.render()
    assert "the reader can use.\n\n```voice\npinned = true\n```\n\n## 2. Banned Words" in text
    assert parse_rules(text).section("Fewer Words").data == RuleData(pinned=True)


@pytest.mark.parametrize("title", ["Fewer Words", "Banned Words", "Contractions"])
def test_adding_data_and_taking_it_away_leaves_the_text_as_it_was(title: str) -> None:
    rules = parse_rules(RULES)
    original = rules.section(title).data
    data = RuleData(pinned=True, banned=(Banned(words=("whilst",), alternatives=("while",)),))
    there = rules.with_data(title, data)
    back = there.with_data(title, RuleData()).with_data(title, original)
    assert back.render() == RULES


def test_data_added_to_a_last_rule_with_no_final_newline_comes_off_cleanly() -> None:
    text = "## Last\n\nNo final newline"
    there = parse_rules(text).with_data("Last", RuleData(pinned=True))
    assert parse_rules(there.render()).section("Last").data == RuleData(pinned=True)
    assert there.with_data("Last", RuleData()).render() == text


def test_written_data_reads_back_the_same() -> None:
    data = RuleData(
        pinned=True,
        banned=(
            Banned(words=("naïve", 'say "so"', "back\\slash")),
            Banned(pattern="—", description="an em-dash", alternatives=("a comma", "a colon")),
            Banned(pattern=r"\s--\s"),
            Banned(description="a loose one", examples=("as in this",), alternatives=("plainly",)),
        ),
        evidence=Evidence(supporting=12, against=3),
    )
    text = parse_rules(RULES).with_data("Contractions", data).render()
    assert parse_rules(text).section("Contractions").data == data


def test_written_data_holds_no_non_ascii_character() -> None:
    data = RuleData(banned=(Banned(pattern="—"), Banned(pattern="\U0001f600")))
    block = parse_rules(RULES).with_data("Contractions", data).section("Contractions").text
    assert block.isascii()


def test_a_block_written_with_no_blank_line_before_it_comes_off_cleanly() -> None:
    text = "## A\nText\n```voice\npinned = true\n```\n"
    assert parse_rules(text).with_data("A", RuleData()).render() == "## A\nText\n"


def test_default_data_for_a_rule_with_no_block_changes_nothing() -> None:
    assert parse_rules(RULES).with_data("Contractions", RuleData()).render() == RULES


@pytest.mark.parametrize("pattern", ["x*", "(?m)[ \\t]*$", "\\b", ""])
def test_a_pattern_that_can_match_empty_text_is_refused(pattern: str) -> None:
    with pytest.raises(ValueError, match="pattern"):
        Banned(pattern=pattern)


def test_a_word_of_spaces_alone_is_refused() -> None:
    with pytest.raises(ValueError, match="other than a space"):
        Banned(words=(" ",))


def test_a_word_that_isnt_valid_unicode_is_refused() -> None:
    with pytest.raises(ValueError, match="Unicode"):
        Banned(words=("\ud800",))


@pytest.mark.parametrize(
    "make",
    [
        lambda: Banned(),
        lambda: Banned(words=("a",), pattern="b"),
        lambda: Banned(description="loose"),
        lambda: Banned(examples=("an example",)),
        lambda: Banned(words=("a",), description=" "),
        lambda: Banned(words=("a",), alternatives=("",)),
        lambda: Banned(description="loose", examples=(" ",)),
        lambda: Banned(words=("a",), alternatives="b"),  # type: ignore[arg-type]
        lambda: Banned(words=("a",), description="a word needs none"),
        lambda: Banned(words=("a",), examples=("an example",)),
        lambda: Banned(pattern="x", examples=("an example",)),
        lambda: Banned(pattern="x", description=3),  # type: ignore[arg-type]
        lambda: Banned(pattern=3),  # type: ignore[arg-type]
        lambda: Banned(words=("a", 3)),  # type: ignore[arg-type]
    ],
    ids=[
        "nothing banned",
        "a word and a pattern",
        "a description with no example",
        "an example with no description",
        "a blank description",
        "an empty alternative",
        "a blank example",
        "alternatives as one text",
        "a description on a word",
        "examples on a word",
        "examples on a pattern",
        "a description that isn't text",
        "a pattern that isn't text",
        "a word that isn't text",
    ],
)
def test_a_banned_entry_that_isnt_one_thing_clearly_is_refused(make: object) -> None:
    with pytest.raises(ValueError):  # noqa: PT011
        make()  # type: ignore[operator]


def test_a_banned_entry_says_what_kind_it_is() -> None:
    assert Banned(words=("whilst",)).kind == "word"
    assert Banned(pattern=r",\s+so\b").kind == "pattern"
    assert Banned(
        description="a trailing 'X, not Y'", examples=("measured, not assumed",)
    ).kind == ("loose")


def test_the_document_remembers_the_text_it_was_read_from() -> None:
    rules = parse_rules(RULES)
    assert rules.with_data("Fewer Words", RuleData(pinned=True)).source == RULES


# The essence.

ESSENCE = """\
# Essence

## Plain and Blunt

Says the thing.

```voice
pinned = true
unifies = ["Fewer Words", "Banned Words"]
```
"""


def test_the_essence_reads_its_claims_and_their_data() -> None:
    essence = parse_essence(ESSENCE)
    assert essence.section("Plain and Blunt").data == ClaimData(
        pinned=True, unifies=("Fewer Words", "Banned Words")
    )
    assert essence.render() == ESSENCE


@pytest.mark.parametrize(
    ("block", "message"),
    [
        ("unifies = 'Fewer Words'", "unifies"),
        ("unifies = ['']", "unifies"),
        ("banned = []", "banned"),
    ],
)
def test_a_claim_takes_only_its_own_keys(block: str, message: str) -> None:
    with pytest.raises(VoiceFormatError, match=message):
        parse_essence(f"## Claim\n\n```voice\n{block}\n```\n")


@pytest.mark.parametrize(
    "data",
    [
        ClaimData(unifies=("Fewer Words",)),
        ClaimData(pinned=True),
        ClaimData(pinned=True, unifies=("A",)),
    ],
)
def test_claim_data_writes_back_and_reads_the_same(data: ClaimData) -> None:
    text = parse_essence(ESSENCE).with_data("Plain and Blunt", data).render()
    assert parse_essence(text).section("Plain and Blunt").data == data


# Any text survives the trip.

fragments = [
    "#",
    "## ",
    "### ",
    "\n",
    "\r\n",
    "```",
    "````",
    "~~~",
    "voice",
    "pinned = true",
    "a",
    " ",
    "1. ",
]
markdownish = st.lists(st.sampled_from(fragments), max_size=40).map("".join)


@given(markdownish)
def test_any_text_writes_back_exactly_or_is_refused(text: str) -> None:
    try:
        rules = parse_rules(text)
    except VoiceFormatError:
        return
    assert rules.render() == text


# Edges the review found.


@pytest.mark.parametrize("fence", ["~~~", "```"])
def test_data_for_a_section_ending_inside_an_open_code_block_is_refused(fence: str) -> None:
    with pytest.raises(VoiceFormatError, match="unclosed"):
        parse_rules(f"## A\n\n{fence}\ncode\n").with_data("A", RuleData(pinned=True))


def test_mixed_line_endings_come_back_exactly_after_an_add_and_a_remove() -> None:
    text = "## A\r\nText\n"
    there = parse_rules(text).with_data("A", RuleData(pinned=True))
    assert parse_rules(there.render()).section("A").data == RuleData(pinned=True)
    assert there.with_data("A", RuleData()).render() == text


def test_an_indented_voice_block_is_ordinary_code() -> None:
    text = "## A\n\n- item\n\n  ```voice\n  pinned = true\n  ```\n"
    rules = parse_rules(text)
    assert rules.section("A").data == RuleData()
    updated = rules.with_data("A", RuleData(pinned=True)).render()
    assert updated == text + "\n```voice\npinned = true\n```\n"


@pytest.mark.parametrize(
    ("heading", "number", "title"),
    [
        ("## 2.0 Migration", None, "2.0 Migration"),
        ("## 1.5x Faster", None, "1.5x Faster"),
        ("## 10. Banned Words", 10, "Banned Words"),
        ("## 3.\tTabbed", 3, "Tabbed"),
    ],
)
def test_a_number_needs_a_space_after_its_dot(heading: str, number: int | None, title: str) -> None:
    section = parse_rules(heading + "\n").sections[0]
    assert (section.number, section.title) == (number, title)


@pytest.mark.parametrize(
    "make",
    [
        lambda: ClaimData(unifies=("",)),
        lambda: ClaimData(unifies=("\ud800",)),
        lambda: ClaimData(pinned="yes"),  # type: ignore[arg-type]
        lambda: RuleData(pinned="yes"),  # type: ignore[arg-type]
        lambda: RuleData(banned="load-bearing"),  # type: ignore[arg-type]
        lambda: RuleData(banned=("load-bearing",)),  # type: ignore[arg-type]
        lambda: RuleData(evidence=3),  # type: ignore[arg-type]
        lambda: ClaimData(unifies=(3,)),  # type: ignore[arg-type]
    ],
    ids=[
        "an empty name",
        "a lone surrogate",
        "claim pinned that isn't a bool",
        "rule pinned too",
        "banned that isn't entries",
        "a banned entry that isn't a Banned",
        "evidence that isn't an Evidence",
        "a name that isn't text",
    ],
)
def test_data_that_couldnt_be_read_back_is_refused_when_made(make: object) -> None:
    with pytest.raises(ValueError):  # noqa: PT011
        make()  # type: ignore[operator]


def test_a_byte_order_mark_stays_in_the_preamble() -> None:
    text = "\ufeff## 1. First\n\nx\n\n## 2. Second\n"
    rules = parse_rules(text)
    assert [section.title for section in rules.sections] == ["First", "Second"]
    assert rules.preamble == "\ufeff"
    assert rules.render() == text


def test_unchanged_data_leaves_the_block_as_the_person_wrote_it() -> None:
    text = "## A\n\n```voice\n# a note I keep\npinned   =   true\n```\n"
    assert parse_rules(text).with_data("A", RuleData(pinned=True)).render() == text


def test_taking_out_a_block_keeps_the_paragraphs_around_it_apart() -> None:
    text = "## A\n\nFirst para.\n\n```voice\npinned = true\n```\nSecond para.\n"
    assert parse_rules(text).without_blocks() == "## A\n\nFirst para.\n\nSecond para.\n"


def test_one_alternative_or_example_can_be_written_as_plain_text() -> None:
    text = (
        '## A\n\n```voice\n[[banned]]\nword = "whilst"\nalternatives = "while"\n\n'
        '[[banned]]\ndescription = "loose"\nexamples = "one example"\n```\n'
    )
    assert parse_rules(text).section("A").data.banned == (
        Banned(words=("whilst",), alternatives=("while",)),
        Banned(description="loose", examples=("one example",)),
    )


def test_a_rules_own_keys_after_a_banned_entry_say_where_they_go() -> None:
    text = '## A\n\n```voice\n[[banned]]\nword = "whilst"\npinned = true\n```\n'
    with pytest.raises(VoiceFormatError, match="before the first"):
        parse_rules(text)


def test_a_new_section_goes_at_the_end_numbered_after_the_last() -> None:
    rules = parse_rules(RULES)
    added = rules.with_section("Lead With the Answer", "Lead with it.\n\nStated today.", RuleData())
    assert (
        added.render() == RULES + "\n## 3. Lead With the Answer\n\nLead with it.\n\nStated today.\n"
    )
    assert added.source == rules.source
    assert [section.title for section in added.sections][-1] == "Lead With the Answer"
    assert added.sections[-1].number == 3


def test_a_new_section_in_unnumbered_rules_has_no_number() -> None:
    rules = parse_rules("## Plain\n\nSay it.")
    added = rules.with_section("Short", "Keep it short.", RuleData())
    assert added.render() == "## Plain\n\nSay it.\n\n## Short\n\nKeep it short.\n"
    assert added.sections[-1].number is None


def test_a_new_section_starts_an_empty_document_and_keeps_its_line_endings() -> None:
    assert parse_rules("").with_section("A", "Text.", RuleData()).render() == "## A\n\nText.\n"
    crlf = parse_rules("## 1. A\r\n\r\nText.\r\n")
    added = crlf.with_section("B", "One.\nTwo.", RuleData())
    assert added.render() == "## 1. A\r\n\r\nText.\r\n\r\n## 2. B\r\n\r\nOne.\r\nTwo.\r\n"


def test_a_new_section_takes_its_data_in_a_voice_block() -> None:
    data = RuleData(banned=(Banned(words=("leverage",), alternatives=("use",)),))
    added = parse_rules("").with_section("No Leverage", "Say use.", data)
    assert added.render() == (
        '## No Leverage\n\nSay use.\n\n```voice\n[[banned]]\nword = "leverage"\n'
        'alternatives = ["use"]\n```\n'
    )
    assert parse_rules(added.render()).section("No Leverage").data == data


@pytest.mark.parametrize(
    ("title", "body"),
    [
        ("Fewer Words", "Taken."),
        ("", "No title."),
        ("Two\nLines", "Text."),
        ("Ends in hashes ##", "Text."),
        ("A", "Text.\n\n## B\n\nA second section."),
        ("A", "```\nunclosed code"),
    ],
)
def test_a_new_section_that_wouldnt_read_back_as_itself_is_refused(title: str, body: str) -> None:
    with pytest.raises(ValueError, match="section"):
        parse_rules(RULES).with_section(title, body, RuleData())


def test_rules_ending_inside_open_code_take_no_new_section() -> None:
    with pytest.raises(ValueError, match="section"):
        parse_rules("## A\n\n```\ncode never closed\n").with_section("B", "Text.", RuleData())


def test_own_writing_is_counted_beside_for_and_against_and_written_only_when_there() -> None:
    text = "## A\n\n```voice\nevidence = { for = 2, against = 1, own = 3 }\n```\n"
    assert parse_rules(text).section("A").data.evidence == Evidence(2, 1, 3)
    none = parse_rules("## A\n\nText.\n").with_data("A", RuleData(evidence=Evidence(2, 1)))
    assert "evidence = { for = 2, against = 1 }\n" in none.render()
    own = parse_rules("## A\n\nText.\n").with_data("A", RuleData(evidence=Evidence(own=4)))
    assert "evidence = { for = 0, against = 0, own = 4 }\n" in own.render()
