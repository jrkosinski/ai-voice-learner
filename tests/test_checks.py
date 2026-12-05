"""`check`: the rules' declared checks, run by plain code over a text."""

import re
from pathlib import Path

import pytest

from voice_learner.adapters.voice_folder import VoiceFolder
from voice_learner.core.checks import Finding, check
from voice_learner.core.documents import Check, RuleData, parse_essence, parse_rules
from voice_learner.core.voice import Settings, Voice

RULES = """\
## Banned Words

```voice
check = { words = ["genuinely", "load-bearing", "nothing else"], patterns = [",\\\\s+so\\\\b"] }
```

## No Em-dashes

```voice
check = { patterns = ["\\u2014"] }
```

## Contractions

Use them.
"""


def make_voice(rules: str = RULES) -> Voice:
    return Voice(
        settings=Settings(name="default"),
        rules=parse_rules(rules),
        essence=parse_essence(""),
        examples="",
    )


def test_a_banned_word_is_found_with_its_rule_and_line() -> None:
    assert check(make_voice(), "First line.\nThis is genuinely odd.\n") == [
        Finding(rule="Banned Words", line=2, found="genuinely", reason="uses 'genuinely'")
    ]


@pytest.mark.parametrize("text", ["Genuinely.", "GENUINELY so", "it's genuinely, truly"])
def test_a_word_is_found_whatever_its_case(text: str) -> None:
    assert [finding.found.lower() for finding in check(make_voice(), text)][:1] == ["genuinely"]


@pytest.mark.parametrize("text", ["genuineness", "ungenuinely", "self-genuinely-made"])
def test_a_word_inside_another_isnt_found(text: str) -> None:
    assert check(make_voice(), text) == []


def test_a_hyphenated_word_and_a_phrase_are_found_whole() -> None:
    findings = check(make_voice(), "A load-bearing wall, and nothing else.")
    assert [finding.found for finding in findings] == ["load-bearing", "nothing else"]


def test_a_pattern_is_found_as_written() -> None:
    findings = check(make_voice(), "It ships Monday, so plan for it. Also a — dash.")
    assert [(finding.rule, finding.found) for finding in findings] == [
        ("Banned Words", ", so"),
        ("No Em-dashes", "—"),
    ]
    assert findings[0].reason == "matches ',\\s+so\\b'"


def test_findings_come_in_the_order_they_appear() -> None:
    findings = check(make_voice(), "a — b\ngenuinely\nc — d\n")
    assert [finding.line for finding in findings] == [1, 2, 3]


def test_code_spans_and_code_blocks_arent_checked() -> None:
    text = (
        "Use `genuinely` here.\n"
        "```\n"
        "genuinely — in a block\n"
        "```\n"
        "~~~python\n"
        "x = 'genuinely'\n"
        "~~~\n"
        "But genuinely here, on line 8.\n"
    )
    findings = check(make_voice(), text)
    assert [(finding.found, finding.line) for finding in findings] == [("genuinely", 8)]


def test_a_rule_with_no_check_finds_nothing_and_neither_does_an_empty_text() -> None:
    assert check(make_voice("## Contractions\n\nUse them.\n"), "genuinely") == []
    assert check(make_voice(), "") == []


def test_the_example_voice_catches_its_own_banned_words_and_dashes() -> None:
    voice = VoiceFolder(Path(__file__).resolve().parents[1] / "examples" / "voices" / "default")
    findings = check(voice.load(), "It is genuinely load-bearing — and whilst so.")
    found = {finding.found.lower() for finding in findings}
    assert {"genuinely", "load-bearing", "whilst", "—"} <= found
    assert all(re.search(r"\S", finding.reason) for finding in findings)


# Edges the review found.


def voice_with(words: tuple[str, ...] = (), patterns: tuple[str, ...] = ()) -> Voice:
    voice = make_voice("## Rule\n\nText.\n")
    data = RuleData(check=Check(words=words, patterns=patterns))
    return Voice(voice.settings, voice.rules.with_data("Rule", data), voice.essence, voice.examples)


@pytest.mark.parametrize(
    "text",
    [
        "1. Run:\n\n    ```\n    genuinely(load)\n    ```\n",
        "> ```\n> x = 'genuinely'\n> ```\n",
        "- item\n  ~~~\n  genuinely\n  ~~~\n",
    ],
    ids=["in a list item", "in a quote", "in a list, tildes"],
)
def test_a_fence_inside_a_list_or_a_quote_isnt_checked(text: str) -> None:
    assert check(make_voice(), text) == []


def test_a_code_span_that_wraps_onto_the_next_line_isnt_checked_and_the_prose_after_is() -> None:
    findings = check(make_voice(), "Set `cut_pass =\ngenuinely` and genuinely use `check`.\n")
    assert [(finding.found, finding.line) for finding in findings] == [("genuinely", 2)]


def test_a_blank_line_ends_a_code_span() -> None:
    findings = check(make_voice(), "A stray ` here.\n\nAnd genuinely ` there.\n")
    assert [finding.found for finding in findings] == ["genuinely"]


def test_a_code_span_doesnt_start_inside_a_longer_run_of_backticks() -> None:
    findings = check(make_voice(), "Type ``` to open a fence, it's genuinely `easy`.\n")
    assert [finding.found for finding in findings] == ["genuinely"]


def test_a_whitespace_pattern_doesnt_match_across_code() -> None:
    assert check(make_voice(), "Set it, `x` so fine.\n") == []


@pytest.mark.parametrize("text", ["and nothing\nelse here", "and nothing  else here"])
def test_a_phrase_is_found_across_a_line_break_or_a_double_space(text: str) -> None:
    assert [finding.rule for finding in check(make_voice(), text)] == ["Banned Words"]


@pytest.mark.parametrize(
    ("word", "text"),
    [
        ("\u2014", "a\u2014b"),
        ("--", "x--y"),
        ("e.g.", "see e.g.this"),
        ("genuinely ", "it's genuinely so"),
    ],
)
def test_a_word_edged_with_punctuation_or_space_is_found_next_to_letters(
    word: str, text: str
) -> None:
    assert len(check(voice_with(words=(word,)), text)) == 1


def test_a_byte_order_mark_doesnt_hide_the_first_fence() -> None:
    findings = check(make_voice(), "\ufeff```\ncode\n```\nThis is genuinely prose.\n")
    assert [(finding.found, finding.line) for finding in findings] == [("genuinely", 4)]


@pytest.mark.parametrize(
    "text",
    [
        "See [the guide](https://example.com/docs/genuinely/teams).",
        "Read https://x.io/genuinely/ first.",
        "[guide]: ./genuinely/notes.md",
        "Note <!-- genuinely --> here.",
        "At <https://x.io/genuinely/> for more.",
        'A <span class="genuinely">tag</span> here.',
    ],
    ids=[
        "a link destination",
        "a bare url",
        "a reference definition",
        "an html comment",
        "an autolink",
        "an html tag",
    ],
)
def test_links_and_html_arent_checked_as_prose(text: str) -> None:
    assert check(make_voice(), text) == []


def test_a_links_text_is_checked() -> None:
    findings = check(make_voice(), "See [genuinely good](https://example.com).")
    assert [finding.found for finding in findings] == ["genuinely"]
