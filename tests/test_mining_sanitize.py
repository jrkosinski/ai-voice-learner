"""Keeping named terms out of a mined pair: swapped for a placeholder, or the pair dropped."""

import pytest

from voice_eval.mining.sanitize import PLACEHOLDER, sanitize, scrub, terms

TERMS = ["Acme", "Project Kite"]


def test_the_terms_are_a_files_lines_without_blanks_or_comments() -> None:
    assert terms("# kept out\nAcme\n\n  Project Kite  \n") == ["Acme", "Project Kite"]


def test_a_mention_is_found_in_any_case_and_joined_to_other_words() -> None:
    assert scrub("ACME and acme-core and project kite.", TERMS) == (
        f"{PLACEHOLDER} and {PLACEHOLDER}-core and {PLACEHOLDER}."
    )


def test_a_pair_with_no_mention_is_kept_as_it_is() -> None:
    assert sanitize("We will ship it.", "We ship it.", TERMS) == ("We will ship it.", "We ship it.")


def test_a_mention_the_edit_leaves_alone_is_swapped_on_both_sides() -> None:
    assert sanitize("Acme will genuinely ship it.", "Acme will ship it.", TERMS) == (
        f"{PLACEHOLDER} will genuinely ship it.",
        f"{PLACEHOLDER} will ship it.",
    )


def test_a_pair_whose_edit_touches_a_mention_is_dropped() -> None:
    assert sanitize("Acme will ship it.", "The team will ship it.", TERMS) is None
    assert sanitize("We ship it.", "Acme ships it.", TERMS) is None


def test_a_pair_that_only_changed_a_mentions_case_is_dropped() -> None:
    assert sanitize("ACME ships.", "Acme ships.", TERMS) is None


@pytest.mark.parametrize(
    "text",
    [
        "Project  Kite ships.",
        "Project **Kite** ships.",
        "Project-Kite ships.",
        "project_kite ships.",
        "Project\u00a0Kite ships.",
    ],
)
def test_a_term_of_several_words_is_found_whatever_lies_between_them(text: str) -> None:
    scrubbed = scrub(text, TERMS)
    assert scrubbed.startswith(PLACEHOLDER)
    assert "kite" not in scrubbed.lower()


def test_a_term_inside_a_word_isnt_a_mention() -> None:
    assert scrub("The same sample was used.", ["Sam"]) == "The same sample was used."
    assert sanitize("It is the same plan.", "It is the plan.", ["Sam"]) == (
        "It is the same plan.",
        "It is the plan.",
    )


def test_a_term_joined_to_a_capitalized_word_is_a_mention() -> None:
    assert scrub("AcmeCorp ships.", TERMS) == f"{PLACEHOLDER}Corp ships."


def test_the_placeholder_is_put_in_once() -> None:
    assert scrub("Acme ships.", ["Acme", "name"]) == f"{PLACEHOLDER} ships."


def test_a_term_with_no_letters_or_digits_finds_nothing() -> None:
    assert sanitize("A -- B.", "A, B.", ["--"]) == ("A -- B.", "A, B.")
