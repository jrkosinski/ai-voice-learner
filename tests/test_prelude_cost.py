"""PRELUDE's cost: the edit distance between the agent's text and the user's, in tokens."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from voice_eval.prelude.cost import edit_cost, tokens


def test_words_and_punctuation_are_tokens_and_spacing_isnt() -> None:
    assert tokens("Hi,  there.\nBye!") == ["Hi", ",", "there", ".", "Bye", "!"]


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("a well-known state-of-the-art one", ["a", "well-known", "state-of-the-art", "one"]),
        ("up 3.5% or 1,200", ["up", "3.5", "%", "or", "1,200"]),
        ("so... or so\u2026", ["so", "...", "or", "so", "\u2026"]),
        ("don't, e.g. this", ["don't", ",", "e.g", ".", "this"]),
        (
            "love \u2764\ufe0f and \U0001f44d\U0001f3fd",
            ["love", "\u2764\ufe0f", "and", "\U0001f44d\U0001f3fd"],
        ),
        ("a \U0001f469\u200d\U0001f4bb b", ["a", "\U0001f469\u200d\U0001f4bb", "b"]),
    ],
)
def test_words_numbers_ellipses_and_emoji_are_one_token_each(text: str, found: list[str]) -> None:
    assert tokens(text) == found


@pytest.mark.parametrize(
    ("before", "after", "cost"),
    [
        ("The cat sat.", "The cat sat.", 0),
        ("The cat sat.", "The dog sat.", 1),
        ("The cat sat.", "The black cat sat.", 1),
        ("Hi, there.", "Hi there.", 1),
        ("", "two words", 2),
        ("a  b\n", "a b", 0),
    ],
)
def test_the_cost_counts_token_edits(before: str, after: str, cost: int) -> None:
    assert edit_cost(before, after) == cost


@given(st.text(max_size=40), st.text(max_size=40))
def test_the_cost_is_symmetric_and_bounded(before: str, after: str) -> None:
    cost = edit_cost(before, after)
    assert cost == edit_cost(after, before)
    assert edit_cost(before, before) == 0
    assert cost <= max(len(tokens(before)), len(tokens(after)))
