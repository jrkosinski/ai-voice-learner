"""Sorting the changes between two versions of a document: the edits that only swap or cut words."""

import pytest

from voice_eval.mining.edits import Change, changes, paragraphs


def test_a_paragraph_is_its_lines_joined_and_blank_lines_split_them() -> None:
    assert paragraphs("One line\nwrapped here.\n\nAnother.\n") == [
        "One line wrapped here.",
        "Another.",
    ]


def test_headings_tables_code_and_comments_arent_prose() -> None:
    text = (
        "# A Heading\n\n"
        "| a | b |\n|---|---|\n| 1 | 2 |\n\n"
        "```\ncode here\n```\n\n"
        "<!-- a note -->\n\n"
        "Prose.\n"
    )
    assert paragraphs(text) == ["Prose."]


def test_each_list_item_is_a_paragraph_of_its_own() -> None:
    text = "- First item,\n  wrapped.\n- Second item.\n1. Numbered.\n"
    assert paragraphs(text) == ["First item, wrapped.", "Second item.", "Numbered."]


BEFORE = (
    "Intro stays the same here.\n\nThe team will genuinely deliver the plan in March.\n\nEnd.\n"
)


@pytest.mark.parametrize(
    "after",
    [
        "Intro stays the same here.\n\nThe team will deliver the plan in March.\n\nEnd.\n",
        "Intro stays the same here.\n\nThe squad will deliver the plan in March.\n\nEnd.\n",
    ],
    ids=["a cut", "a swap"],
)
def test_a_cut_or_a_swap_inside_a_paragraph_is_kept(after: str) -> None:
    found = changes(BEFORE, after)
    assert found.kept == [
        Change("The team will genuinely deliver the plan in March.", paragraphs(after)[1])
    ]


def test_a_paragraph_added_is_dropped_and_counted() -> None:
    after = BEFORE.replace("End.", "A whole new paragraph of content.\n\nEnd.")
    found = changes(BEFORE, after)
    assert (found.kept, found.added) == ([], 1)


def test_a_paragraph_rewritten_past_recognition_is_dropped_and_counted() -> None:
    after = BEFORE.replace(
        "The team will genuinely deliver the plan in March.",
        "Nothing about this sentence resembles what stood here before it.",
    )
    found = changes(BEFORE, after)
    assert (found.kept, found.rewritten) == ([], 1)


def test_a_paragraph_that_grows_by_a_clause_is_dropped_and_counted() -> None:
    after = BEFORE.replace(
        "in March.", "in March. It needs the review board to sign off on the budget first."
    )
    found = changes(BEFORE, after)
    assert (found.kept, found.grown) == ([], 1)


def test_rewrapping_and_moving_paragraphs_change_nothing() -> None:
    rewrapped = (
        "Intro stays the\nsame here.\n\nEnd.\n\n"
        "The team will genuinely deliver the plan in March.\n"
    )
    assert changes(BEFORE, rewrapped).kept == []


def test_two_paragraphs_edited_together_are_paired_with_their_own() -> None:
    before = "Alpha beta gamma delta one.\n\nOmega psi chi phi two.\n"
    after = "Alpha beta gamma one.\n\nOmega psi chi two.\n"
    assert changes(before, after).kept == [
        Change("Alpha beta gamma delta one.", "Alpha beta gamma one."),
        Change("Omega psi chi phi two.", "Omega psi chi two."),
    ]


def test_a_change_in_spacing_alone_is_no_edit() -> None:
    found = changes("Two  spaces here.\n", "Two spaces here.\n")
    assert (found.kept, found.added, found.rewritten, found.grown) == ([], 0, 0, 0)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("We ship the plan in March this year.", "We ship the plan in April this year."),
        ("The team meets on day 12 of the month.", "The team meets on day 14 of the month."),
        ("The file lives in `docs/old.md` for now.", "The file lives in `docs/new.md` for now."),
        ("See the page at the link for details.", "See the page at https://x.io for details."),
        (
            "The venture is called Data Framework now.",
            "The venture is called Dating Framework now.",
        ),
        ("[ ] the budget line is confirmed first.", "[x] the budget line is confirmed first."),
    ],
    ids=["a name", "a number", "a code span", "a link", "a name changed", "a box ticked"],
)
def test_an_edit_to_a_fact_is_dropped_as_content(before: str, after: str) -> None:
    found = changes(f"{before}\n", f"{after}\n")
    assert (found.kept, found.content) == ([], 1)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("The team will ship it.", "Our team will ship it."),
        ("We ship it — and then rest.", "We ship it, and then rest."),
        ("It works. Genuinely it does.", "It works. It does."),
    ],
    ids=["a sentence's first word", "punctuation", "a capital after a full stop"],
)
def test_an_edit_to_the_writing_is_kept(before: str, after: str) -> None:
    assert changes(f"{before}\n", f"{after}\n").kept == [Change(before, after)]


def test_a_quote_marker_isnt_part_of_the_paragraph() -> None:
    assert paragraphs("> - An item in a quote.\n>\n> Quoted prose.\n") == [
        "An item in a quote.",
        "Quoted prose.",
    ]


@pytest.mark.parametrize(
    "text",
    [
        "---\nstatus: draft\nowner: team\n---\n\nProse.\n",
        "<!-- start\ninner generated text\n-->\n\nProse.\n",
        "A Setext Heading\n================\n\nProse.\n",
        "Another Heading\n---\n\nProse.\n",
        "a | b\n--- | ---\n1 | 2\n\nProse.\n",
    ],
    ids=["front matter", "a comment over lines", "a setext heading", "a dashed heading", "a table"],
)
def test_more_that_isnt_prose(text: str) -> None:
    assert paragraphs(text) == ["Prose."]


def test_a_wrapped_line_starting_with_a_hash_is_prose() -> None:
    assert paragraphs("The fix is in\n#123, merged.\n") == ["The fix is in #123, merged."]


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("Owner: Sam runs the rollout.", "Owner: Alex runs the rollout."),
        ("Sam runs the rollout for the team.", "Alex runs the rollout for the team."),
        ("Kite ships first, then we watch Kite.", "It ships first, then we watch Kite."),
    ],
    ids=["after a colon", "one for another", "a name seen mid-sentence"],
)
def test_a_name_at_a_sentences_start_is_a_fact(before: str, after: str) -> None:
    assert changes(f"{before}\n", f"{after}\n").content == 1


def test_a_cut_that_starts_a_sentence_afresh_is_writing() -> None:
    before = (
        "Identifiable cost lands in the region of the budget for the whole season, dominated by "
        "the runner."
    )
    after = "Roughly the budget for the whole season, dominated by the runner."
    assert changes(f"{before}\n", f"{after}\n").kept == [Change(before, after)]


def test_each_dropped_paragraph_is_counted_once_by_why() -> None:
    rewritten = changes(
        BEFORE,
        BEFORE.replace(
            "The team will genuinely deliver the plan in March.",
            "Nothing here resembles what stood before it at all.",
        ),
    )
    assert (rewritten.rewritten, rewritten.added) == (1, 0)
    moved = changes("A.\n\nB b b.\n\nC.\n", "A.\n\nC.\n\nB b b.\n")
    assert (moved.moved, moved.added, moved.cut) == (1, 0, 0)
    cut = changes("A.\n\nB b b.\n\nC.\n", "A.\n\nC.\n")
    assert (cut.cut, cut.added) == (1, 0)


def test_a_rule_between_paragraphs_isnt_prose() -> None:
    assert paragraphs("A.\n\n***\n\nB.\n") == ["A.", "B."]


def test_a_paragraph_cut_beside_an_edited_one_is_counted_cut() -> None:
    before = "Alpha beta gamma delta one.\n\nTotally different words.\n"
    found = changes(before, "Alpha beta gamma one.\n")
    assert (len(found.kept), found.cut, found.rewritten) == (1, 1, 0)
