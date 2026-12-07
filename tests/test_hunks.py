"""Splitting a change from one text to the next into hunks: the paragraphs that changed."""

import pytest

from voice_learner.core import hunks as hunks_module
from voice_learner.core.hunks import Hunk, hunks, paragraphs

DRAFT = "## Who does what\n\nThe team will genuinely ship it.\n\nIt reports weekly.\n\nEnd.\n"


def test_a_paragraph_edited_is_a_hunk_of_it_before_and_after() -> None:
    after = DRAFT.replace("will genuinely ship", "ships")
    assert hunks(DRAFT, after) == [Hunk("The team will genuinely ship it.", "The team ships it.")]


def test_a_paragraph_cut_has_nothing_after_and_one_added_nothing_before() -> None:
    cut = DRAFT.replace("It reports weekly.\n\n", "")
    added = DRAFT.replace("End.", "A paragraph of my own.\n\nEnd.")
    assert hunks(DRAFT, cut) == [Hunk("It reports weekly.", "")]
    assert hunks(DRAFT, added) == [Hunk("", "A paragraph of my own.")]


def test_a_heading_is_a_paragraph_of_its_own() -> None:
    after = DRAFT.replace("## Who does what", "## Who Does What")
    assert hunks(DRAFT, after) == [Hunk("Who does what", "Who Does What")]


@pytest.mark.parametrize(
    "after",
    [
        "## Who does what\n\nThe team will genuinely\nship it.\n\nIt reports weekly.\n\nEnd.\n",
        "## Who does what\n\nIt reports weekly.\n\nThe team will genuinely ship it.\n\nEnd.\n",
        DRAFT.replace("\n", "\r\n"),
    ],
    ids=["rewrapped", "moved", "other line endings"],
)
def test_a_change_to_layout_alone_is_no_hunk(after: str) -> None:
    assert hunks(DRAFT, after) == []


def test_an_edited_paragraph_and_a_cut_one_beside_it_are_told_apart() -> None:
    before = "Alpha beta gamma delta one.\n\nTotally different words.\n"
    assert hunks(before, "Alpha beta gamma one.\n") == [
        Hunk("Alpha beta gamma delta one.", "Alpha beta gamma one."),
        Hunk("Totally different words.", ""),
    ]


def test_a_paragraph_rewritten_past_recognition_is_cut_and_added() -> None:
    after = DRAFT.replace("The team will genuinely ship it.", "Nothing here is like what was.")
    assert hunks(DRAFT, after) == [
        Hunk("The team will genuinely ship it.", ""),
        Hunk("", "Nothing here is like what was."),
    ]


def test_code_tables_and_comments_arent_paragraphs() -> None:
    text = "```\ncode\n```\n\n| a | b |\n|---|---|\n\n<!-- note -->\n\n- An item.\n- Another.\n"
    assert paragraphs(text) == ["An item.", "Another."]


def test_headings_can_be_left_out() -> None:
    assert paragraphs("# Title\n\nSetext\n======\n\nProse.\n", headings=False) == ["Prose."]
    assert paragraphs("# Title\n\nSetext\n======\n\nProse.\n") == ["Title", "Setext", "Prose."]


def test_a_repeated_heading_moved_leaves_the_other_ones_edit() -> None:
    before = "## Why\n\nIt saves time.\n\n## Why\n\nIt costs less.\n\nThe end.\n"
    after = "## Why It Matters\n\nIt saves time.\n\nIt costs less.\n\nThe end.\n\n## Why\n"
    assert hunks(before, after) == [Hunk("Why", "Why It Matters")]


def test_a_paragraph_moved_and_copied_once_more_is_one_addition() -> None:
    assert hunks("A paragraph here.\n\nB.\n", "B.\n\nA paragraph here.\n\nA paragraph here.\n") == [
        Hunk("", "A paragraph here.")
    ]


def test_a_paragraph_moved_and_edited_is_an_edit() -> None:
    before = "The team will genuinely ship it in March.\n\nSecond para.\n\nThird para.\n"
    after = "Second para.\n\nThird para.\n\nThe team ships it in March.\n"
    assert hunks(before, after) == [
        Hunk("The team will genuinely ship it in March.", "The team ships it in March.")
    ]


def test_each_paragraph_goes_to_the_one_it_fits_best() -> None:
    before = "Alpha beta gamma delta.\n\nAlpha beta gamma delta epsilon zeta.\n"
    after = "Alpha beta gamma delta epsilon.\n\nCompletely new words here.\n"
    assert hunks(before, after) == [
        Hunk("Alpha beta gamma delta.", ""),
        Hunk("Alpha beta gamma delta epsilon zeta.", "Alpha beta gamma delta epsilon."),
        Hunk("", "Completely new words here."),
    ]


def test_a_short_item_edited_by_a_word_is_an_edit() -> None:
    assert hunks("- Ship it.\n- Test it.\n", "- Ship it soon.\n- Test it.\n") == [
        Hunk("Ship it.", "Ship it soon.")
    ]


def test_a_rule_at_the_top_isnt_front_matter() -> None:
    assert hunks("Intro.\n\nSecond.\n", "---\n\nIntro.\n\nSecond.\n") == []
    assert paragraphs("---\ntitle: notes\ntags: [a]\n---\n\nProse.\n") == ["Prose."]
    assert paragraphs("---\nNot front matter, a rule.\n\n---\n\nProse.\n") == [
        "Not front matter, a rule.",
        "Prose.",
    ]


def test_a_wrapped_line_starting_with_a_number_is_part_of_the_paragraph() -> None:
    before = "We shipped the first version in\n2026. Then we kept going.\n"
    after = "We shipped the first version in 2026.\nThen we kept going.\n"
    assert hunks(before, after) == []
    assert paragraphs("Intro line\n1. First\n") == ["Intro line", "First"]


def test_prose_after_a_comment_on_its_line_is_read() -> None:
    assert hunks(
        "<!-- note --> The team will ship it.\n", "<!-- note --> The team ships it.\n"
    ) == [Hunk("The team will ship it.", "The team ships it.")]


def test_indented_code_isnt_prose_and_an_indented_item_continuation_is() -> None:
    assert paragraphs("Prose.\n\n    x = compute(a)\n    # not a heading\n") == ["Prose."]
    assert paragraphs("- Item one\n\n    more of item one.\n") == ["Item one", "more of item one."]


def test_words_alike_in_another_order_arent_one_paragraph() -> None:
    assert hunks("a b c d\n", "d c b a\n") == [Hunk("a b c d", ""), Hunk("", "d c b a")]


def test_front_matter_never_closed_is_read_as_text() -> None:
    assert paragraphs("---\ntitle: notes\n") == ["title: notes"]


def test_a_paragraph_recased_pairs_first_and_the_edit_beside_it_still_pairs() -> None:
    before = "Same words here.\n\nAlpha beta gamma delta.\n"
    assert hunks(before, "same words here\n\nAlpha beta gamma.\n") == [
        Hunk("Same words here.", "same words here"),
        Hunk("Alpha beta gamma delta.", "Alpha beta gamma."),
    ]


def test_a_paragraph_moved_further_than_the_window_and_edited_is_cut_and_added(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(hunks_module, "WINDOW", 1)
    before = "The team will genuinely ship it.\n\nOne.\n\nTwo.\n\nThree.\n"
    after = "Uno.\n\nDos.\n\nTres.\n\nThe team ships it.\n"
    found = hunks(before, after)
    assert Hunk("The team will genuinely ship it.", "") in found
    assert Hunk("", "The team ships it.") in found
