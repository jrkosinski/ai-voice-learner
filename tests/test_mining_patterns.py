"""Reading the curated pairs out of an edit patterns file: the model's line and the person's."""

import pytest

from voice_eval.mining.patterns import Curated, curated

PATTERNS = """\
# Edit Patterns: Default

Intro text.

---

## Count and Characterize

**Mine:** "Two things sit before phase 1, and neither is in-season work."

**Sam's:** "Two things sit before phase 1:"

Commentary about it.

**Mine:** "Two clauses, and the phases
deliver them in order."

**Sam's:** "There are two clauses." Called it "framing", 2026-09-21.

## Unanswered

**Mine:** "A line with no reply."

Just commentary.
"""


def test_each_line_of_the_models_is_paired_with_the_persons_after_it() -> None:
    assert curated(PATTERNS) == [
        Curated(
            "Count and Characterize",
            "Two things sit before phase 1, and neither is in-season work.",
            "Two things sit before phase 1:",
        ),
        Curated(
            "Count and Characterize",
            "Two clauses, and the phases deliver them in order.",
            "There are two clauses.",
        ),
    ]


def test_a_file_with_no_pairs_has_none() -> None:
    assert curated("# Edit Patterns\n\nNothing yet.\n") == []


def test_a_reply_with_no_quoted_line_is_no_pair() -> None:
    text = '## S\n\n**Mine:** "A line."\n\n**Sam\'s:** cut it whole.\n'
    assert curated(text) == []


def test_a_line_with_quotes_inside_it_is_read_whole() -> None:
    text = (
        '## S\n\n**Mine:** "The so-called "framework" is done."\n\n'
        '**Sam\'s:** "It is done." Said so.\n'
    )
    assert curated(text) == [Curated("S", 'The so-called "framework" is done.', "It is done.")]


@pytest.mark.parametrize(
    "reply",
    ['**Sam\'s:** "Two clauses", and Called it "framing" later', '**Sam\'s:** ""'],
    ids=["a quote that never closes cleanly", "an empty quote"],
)
def test_a_reply_that_cant_be_read_cleanly_is_no_pair(reply: str) -> None:
    assert curated(f'## S\n\n**Mine:** "A line."\n\n{reply}\n') == []
