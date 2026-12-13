"""Layers 2 and 3 as the person edits them: their edits told from the system's, recorded, pinned."""

from dataclasses import replace
from datetime import UTC, datetime

from voice_learner.core.documents import ClaimData, Evidence, parse_essence, parse_rules
from voice_learner.core.layers import notice_essence, notice_rules
from voice_learner.core.pairs import Channel

WHEN = datetime(2026, 12, 14, 9, 30, tzinfo=UTC)
WRITTEN = """\
# Writing Style

## 1. Fewer Words

Say the thing.

## 2. Banned Words

```voice
[[banned]]
word = "genuinely"
```
"""


def pinned(text: str) -> list[str]:
    return [section.title for section in parse_rules(text).sections if section.data.pinned]


def test_a_document_the_system_never_wrote_is_pinned_whole_with_nothing_recorded() -> None:
    noticed = notice_rules(parse_rules(WRITTEN), None, now=WHEN)
    assert noticed.pairs == ()
    assert noticed.pinned == ("Fewer Words", "Banned Words")
    assert pinned(noticed.document.render()) == ["Fewer Words", "Banned Words"]
    assert "Say the thing.\n" in noticed.document.render()


def test_nothing_changed_since_the_system_wrote_it_is_nothing_noticed() -> None:
    rules = parse_rules(WRITTEN)
    noticed = notice_rules(rules, WRITTEN, now=WHEN)
    assert (noticed.pairs, noticed.pinned, noticed.document) == ((), (), rules)


def test_a_rule_the_person_edited_is_a_pair_at_layer_two_and_pinned() -> None:
    edited = WRITTEN.replace("Say the thing.", "Say the thing, and stop.")
    noticed = notice_rules(parse_rules(edited), WRITTEN, now=WHEN)
    (pair,) = noticed.pairs
    assert pair.before == "## 1. Fewer Words\n\nSay the thing.\n\n"
    assert pair.after == "## 1. Fewer Words\n\nSay the thing, and stop.\n\n"
    assert (pair.channel, pair.recorded_at, pair.reason) == (Channel.LAYER_EDIT, WHEN, None)
    assert dict(pair.context) == {"layer": "2", "section": "Fewer Words"}
    assert noticed.pinned == ("Fewer Words",)
    assert pinned(noticed.document.render()) == ["Fewer Words"]


def test_a_rule_the_person_added_is_a_pair_from_nothing_and_pinned() -> None:
    added = WRITTEN + "\n## 3. Plain Verbs\n\nUse has, not carries.\n"
    noticed = notice_rules(parse_rules(added), WRITTEN, now=WHEN)
    (pair,) = noticed.pairs
    assert (pair.before, pair.after) == ("", "## 3. Plain Verbs\n\nUse has, not carries.\n")
    assert noticed.pinned == ("Plain Verbs",)


def test_a_rule_the_person_took_out_is_a_pair_to_nothing_and_nothing_is_pinned() -> None:
    cut = WRITTEN.split("## 2.")[0]
    noticed = notice_rules(parse_rules(cut), WRITTEN, now=WHEN)
    (pair,) = noticed.pairs
    assert pair.after == ""
    assert pair.before.startswith("## 2. Banned Words")
    assert noticed.pinned == ()


def test_a_pin_the_person_took_off_is_written_as_false_and_stays_off() -> None:
    held = parse_rules(WRITTEN)
    held = held.with_data("Fewer Words", replace(held.section("Fewer Words").data, pinned=True))
    let_go = WRITTEN.replace("Say the thing.", "Say the thing, mostly.")
    noticed = notice_rules(parse_rules(let_go), held.render(), now=WHEN)
    assert len(noticed.pairs) == 1
    assert noticed.pinned == ()
    assert noticed.document.section("Fewer Words").data.pinned is False
    saved = noticed.document.render()
    later = saved.replace("mostly.", "mostly, and stop.")
    again = notice_rules(parse_rules(later), saved, now=WHEN)
    assert len(again.pairs) == 1
    assert (again.pinned, again.document.section("Fewer Words").data.pinned) == ((), False)


def test_a_rule_the_person_handed_back_isnt_pinned_on_first_sight_or_when_edited() -> None:
    handed = parse_rules(WRITTEN)
    handed = handed.with_data(
        "Fewer Words", replace(handed.section("Fewer Words").data, pinned=False)
    )
    first = notice_rules(parse_rules(handed.render()), None, now=WHEN)
    assert first.pinned == ("Banned Words",)
    added = WRITTEN + "\n## 3. Mine\n\n```voice\npinned = false\n```\n"
    noticed = notice_rules(parse_rules(added), WRITTEN, now=WHEN)
    assert (len(noticed.pairs), noticed.pinned) == (1, ())


def test_renumbering_and_white_space_at_the_ends_of_lines_arent_edits() -> None:
    renumbered = (
        WRITTEN.replace("## 1. Fewer Words", "## 2. Fewer Words")
        .replace("## 2. Banned Words", "## 3. Banned Words")
        .replace("Say the thing.", "Say the thing.  ")
        .replace("# Writing Style\n\n", "# Writing Style\n\n## 1. New\n\nFirst.\n\n")
    )
    noticed = notice_rules(parse_rules(renumbered), WRITTEN, now=WHEN)
    assert [pair.context["section"] for pair in noticed.pairs] == ["New"]
    assert noticed.pinned == ("New",)


def test_a_rule_pinned_already_isnt_pinned_again() -> None:
    held = parse_rules(WRITTEN)
    held = held.with_data("Fewer Words", replace(held.section("Fewer Words").data, pinned=True))
    edited = held.render().replace("Say the thing.", "Say it.")
    noticed = notice_rules(parse_rules(edited), held.render(), now=WHEN)
    assert len(noticed.pairs) == 1
    assert noticed.pinned == ()


def test_the_systems_own_change_on_top_of_what_it_read_isnt_the_persons() -> None:
    read = parse_rules(WRITTEN)
    counted = read.with_data(
        "Banned Words", replace(read.section("Banned Words").data, evidence=Evidence(supporting=2))
    )
    noticed = notice_rules(counted, WRITTEN, now=WHEN)
    assert (noticed.pairs, noticed.pinned, noticed.document) == ((), (), counted)


def test_the_pin_goes_into_the_document_as_the_system_changed_it() -> None:
    edited = parse_rules(WRITTEN.replace("Say the thing.", "Say it."))
    counted = edited.with_data(
        "Banned Words",
        replace(edited.section("Banned Words").data, evidence=Evidence(supporting=2)),
    )
    noticed = notice_rules(counted, WRITTEN, now=WHEN)
    document = noticed.document
    assert document.section("Fewer Words").data.pinned
    assert document.section("Banned Words").data.evidence == Evidence(supporting=2)
    assert document.source == counted.source


def test_the_essence_is_layer_three_and_its_claims_are_pinned_the_same_way() -> None:
    written = "## Plain\n\nPlain and blunt.\n\n## First Person\n\nI write as me.\n"
    edited = written.replace("Plain and blunt.", "Plain, blunt, short.")
    noticed = notice_essence(parse_essence(edited), written, now=WHEN)
    (pair,) = noticed.pairs
    assert dict(pair.context) == {"layer": "3", "section": "Plain"}
    assert noticed.document.section("Plain").data == ClaimData(pinned=True)
    assert noticed.document.section("First Person").data == ClaimData()


def test_the_same_edit_noticed_twice_is_one_pair() -> None:
    edited = parse_rules(WRITTEN.replace("Say the thing.", "Say it."))
    first = notice_rules(edited, WRITTEN, now=WHEN)
    later = notice_rules(edited, WRITTEN, now=WHEN.replace(hour=10))
    assert first.pairs[0].id == later.pairs[0].id


def test_a_section_left_inside_an_open_code_block_is_recorded_but_cant_be_pinned() -> None:
    opened = WRITTEN + "\n## 3. Sample\n\n```\nleft open\n"
    noticed = notice_rules(parse_rules(opened), WRITTEN, now=WHEN)
    assert [pair.context["section"] for pair in noticed.pairs] == ["Sample"]
    assert noticed.pinned == ()


def test_on_first_sight_a_section_pinned_already_isnt_reported_as_pinned_now() -> None:
    held = parse_rules(WRITTEN)
    held = held.with_data("Fewer Words", replace(held.section("Fewer Words").data, pinned=True))
    noticed = notice_rules(parse_rules(held.render()), None, now=WHEN)
    assert noticed.pinned == ("Banned Words",)
    assert pinned(noticed.document.render()) == ["Fewer Words", "Banned Words"]
