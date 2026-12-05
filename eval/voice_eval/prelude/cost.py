"""PRELUDE's cost: the Levenshtein distance between the agent's text and the user's, in tokens.

A token is a word (with any hyphens, apostrophes and points inside it: "state-of-the-art",
"don't", "e.g" before its last point), a number ("3.5", "1,200"), an ellipsis, an emoji with its
modifiers, or one mark of punctuation. PRELUDE tokenized with NLTK, which splits a contraction in
two ("do" and "n't") and treats some abbreviations and symbols its own way. A cost here can differ
from one counted NLTK's way wherever those come up.
"""

from __future__ import annotations

import re

TOKEN = re.compile(
    r"\d+(?:[.,]\d+)+"
    r"|\w+(?:[-'\u2019.]\w+)*"
    r"|\.\.\."
    r"|[^\w\s][\ufe0f\U0001f3fb-\U0001f3ff]*(?:\u200d[^\w\s][\ufe0f\U0001f3fb-\U0001f3ff]*)*"
)


def tokens(text: str) -> list[str]:
    """The text's tokens, in order."""
    return TOKEN.findall(text)


def edit_cost(before: str, after: str) -> int:
    """How many tokens it takes to turn one text into the other: added, removed or swapped."""
    first, second = tokens(before), tokens(after)
    previous = list(range(len(second) + 1))
    for row, token in enumerate(first, start=1):
        current = [row]
        for column, other in enumerate(second, start=1):
            current.append(
                min(
                    previous[column] + 1,
                    current[column - 1] + 1,
                    previous[column - 1] + (token != other),
                )
            )
        previous = current
    return previous[-1]
