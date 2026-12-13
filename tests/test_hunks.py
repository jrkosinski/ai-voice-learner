"""Splitting a change from one text to the next into hunks: the paragraphs that changed."""

import random
from collections import Counter

import pytest
from hypothesis import given
from hypothesis import strategies as st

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


def test_an_empty_list_item_is_no_paragraph() -> None:
    assert paragraphs("Intro.\n\n1. \n+ \n2) \nAfter.\n") == ["Intro.", "After."]
    assert hunks("Intro.\n\n1. \n", "Intro.\n") == []


@pytest.mark.parametrize(
    "item", ["1.", "+", "-", "*", "2)", "+ 1. ", "- + ", "1. # ", "+ ---", "+ |"]
)
def test_an_item_with_no_words_is_no_paragraph_whatever_its_marker(item: str) -> None:
    assert paragraphs(f"Intro.\n\n{item}\n") == ["Intro."]
    assert hunks("Intro.\n\n1. \n", f"Intro.\n\n{item}\n") == []


@pytest.mark.parametrize("marker", ["-", "*", "+", "1."])
def test_the_text_indented_under_an_empty_item_is_the_items(marker: str) -> None:
    assert paragraphs(f"{marker} \n    more text\n") == ["more text"]


def test_each_item_of_a_numbered_list_is_a_paragraph() -> None:
    assert paragraphs("1. a\n2. b\n3. c\n") == ["a", "b", "c"]
    assert paragraphs("1. a\n2. \n3. c\n") == ["a", "c"]
    before = "1. We plan.\n2. The team ships it.\n3. We rest.\n"
    after = before.replace("ships it", "ships it weekly")
    assert hunks(before, after) == [Hunk("The team ships it.", "The team ships it weekly.")]


def test_a_number_in_a_paragraph_starts_no_item() -> None:
    assert paragraphs("We ship in\n2026. Then we rest.\n") == ["We ship in 2026. Then we rest."]
    assert paragraphs("We ship in\n2.\n") == ["We ship in 2."]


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


# Properties: what holds for any text.

# Words with no Markdown in them, few enough that paragraphs share some.
prose_words = st.sampled_from(["the", "team", "ships", "weekly", "plan", "draft", "owner", "edits"])
prose = st.lists(prose_words, min_size=1, max_size=8).map(" ".join)
documents = st.lists(prose, min_size=1, max_size=8, unique=True)

# Pieces of Markdown, joined at random: headings, items, quotes, code, tables and comments.
fragments = [
    "Words",
    " here",
    "\n",
    "\n\n",
    "# ",
    "## ",
    "- ",
    "* ",
    "+ ",
    "1. ",
    "2) ",
    "3.",
    "+",
    "> ",
    "    ",
    "```",
    "~~~",
    "| a | b |",
    "|---|---|",
    "<!-- ",
    " -->",
    "---",
    "===",
    "title: x",
    ".",
    "Other",
]
markdownish = st.lists(st.sampled_from(fragments), max_size=30).map("".join)


@given(markdownish)
def test_a_text_against_itself_has_no_hunks(text: str) -> None:
    assert hunks(text, text) == []


@given(markdownish)
def test_no_paragraph_is_empty_or_padded(text: str) -> None:
    for paragraph in paragraphs(text):
        assert paragraph
        assert paragraph == paragraph.strip()


@given(markdownish, markdownish)
def test_every_hunk_changes_something_and_each_side_is_a_paragraph(before: str, after: str) -> None:
    old, new = paragraphs(before), paragraphs(after)
    for hunk in hunks(before, after):
        assert hunk.before != hunk.after
        assert hunk.before in [*old, ""]
        assert hunk.after in [*new, ""]


@given(markdownish, markdownish)
def test_the_paragraphs_left_out_of_hunks_are_the_same_on_both_sides(
    before: str, after: str
) -> None:
    old, new = Counter(paragraphs(before)), Counter(paragraphs(after))
    found = hunks(before, after)
    cut = Counter(hunk.before for hunk in found if hunk.before)
    added = Counter(hunk.after for hunk in found if hunk.after)
    assert cut <= old
    assert added <= new
    assert old - cut == new - added


@given(documents, st.randoms(use_true_random=False))
def test_paragraphs_put_in_another_order_are_no_hunks(
    document: list[str], shuffler: random.Random
) -> None:
    moved = list(document)
    shuffler.shuffle(moved)
    assert hunks("\n\n".join(document), "\n\n".join(moved)) == []


@given(documents, st.data())
def test_paragraphs_wrapped_anew_are_no_hunks(document: list[str], data: st.DataObject) -> None:
    wrapped = []
    for paragraph in document:
        words = paragraph.split()
        breaks = data.draw(
            st.lists(st.booleans(), min_size=len(words) - 1, max_size=len(words) - 1)
        )
        gaps = ["\n" if broken else " " for broken in breaks]
        wrapped.append(
            words[0] + "".join(gap + word for gap, word in zip(gaps, words[1:], strict=True))
        )
    assert hunks("\n\n".join(document), "\n\n".join(wrapped)) == []


@given(documents, st.data())
def test_one_paragraph_edited_is_one_hunk(document: list[str], data: st.DataObject) -> None:
    index = data.draw(st.integers(0, len(document) - 1))
    edited = f"{document[index]} now"
    after = [*document[:index], edited, *document[index + 1 :]]
    assert hunks("\n\n".join(document), "\n\n".join(after)) == [Hunk(document[index], edited)]


@given(documents, st.data())
def test_one_paragraph_recased_is_one_hunk(document: list[str], data: st.DataObject) -> None:
    index = data.draw(st.integers(0, len(document) - 1))
    recased = document[index].capitalize() + "."
    after = [*document[:index], recased, *document[index + 1 :]]
    assert hunks("\n\n".join(document), "\n\n".join(after)) == [Hunk(document[index], recased)]
