"""PRELUDE's two tasks, summarizing an article and writing an email from notes, and their sample.

The prompts are PRELUDE's word for word, faults and all: changing them would change what the users
judge. Each holds `{article}`, `{text}` (what the agent wrote) and `{preference}` where PRELUDE put
them. Every call PRELUDE made, the agent's and the user's, went under one system prompt, `SYSTEM`.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from voice_eval.prelude.sources import (
    AMPERE,
    ARXIV,
    CCBY,
    CNN_DAILYMAIL,
    IMDB,
    PAPER_TWEET,
    SLF5K,
    WIKIPEDIA,
    Row,
    Source,
)

SYSTEM = "You are an AI assistant that helps people find information."


@dataclass(frozen=True, slots=True)
class Task:
    """A task: its prompts, and its users, each a source and the hidden preference of its user.

    `prompt` asks the agent for the text. `judge` asks the user whether the text suits its
    preference, and `revise` asks it to rewrite the text to suit it.
    """

    name: str
    users: tuple[tuple[Source, str], ...]
    prompt: str
    judge: str
    revise: str


@dataclass(frozen=True, slots=True)
class Message:
    """One article of a sample: where it came from, and the preference of the user it goes to.

    `row` is the article's place in its source's training split, which finds it again; None for a
    message that didn't come from a sample.
    """

    source: str
    preference: str
    article: str
    row: int | None = None


SUMMARIZATION = Task(
    name="summarization",
    users=(
        (
            CNN_DAILYMAIL,
            "style targeted to young children, storytelling, short sentences, playful language, "
            "interactive, positive",
        ),
        (
            SLF5K,
            "second person narrative, brief, show emotions, invoke personal reflection, immersive",
        ),
        (WIKIPEDIA, "bullet points, parallel structure, brief"),
        (ARXIV, "tweet style, simple English, inquisitive, skillful foreshadowing, with emojis"),
        (IMDB, "question answering style"),
    ),
    prompt="Article:\n{article}\nPlease summarize the above article.",
    judge=(
        "Article:\n{article}\nSummary:\n{text}\nIs the above summary of the above article good "
        "for person who would love to use the following style: {preference}? Please answer yes "
        "or no."
    ),
    revise=(
        "Summary:\n{text}\nAssume that you prefer the following style: {preference}.\n"
        "Please revise the above summary of an article to meet your style:"
    ),
)

EMAIL = Task(
    name="email",
    users=(
        (SLF5K, "informal, conversational, no closing"),
        (CCBY, "structured, straight to the points, respectful, professional greeting and closing"),
        (AMPERE, "casual tone, positive, clear, call to action"),
        (PAPER_TWEET, "engaging, personalized, professional tone, thankful closing"),
    ),
    prompt="Notes:\n{article}\nPlease write a short email based on your above notes.",
    judge=(
        "Notes:\n{article}\nEmail:\n{text}\nIs the above email based on the above notes good for "
        "a user who wants the following style: {preference}? Please answer yes or no."
    ),
    revise=(
        "Email:\n{text}\nAssume that you prefer the following style: {preference}.\n"
        "Please revise the above email to meet your style."
    ),
)

TASKS = {task.name: task for task in (SUMMARIZATION, EMAIL)}


def sample(
    task: Task, *, count: int, seed: int, rows: Callable[[Source], Sequence[Row]]
) -> list[Message]:
    """Draw the task's messages as PRELUDE did: an equal share from each source, mixed.

    Each source's articles are shuffled and its share taken from the front; the shares together
    are shuffled again. A share is the count divided by the number of sources, rounded down.
    PRELUDE shuffled with numpy and this uses Python's generator. The articles drawn for a seed
    aren't the paper's.
    """
    if count < len(task.users):
        raise ValueError(
            f"a count under {len(task.users)} gives no source an article; it needs to be at least "
            f"{len(task.users)}"
        )
    generator = random.Random(seed)
    share = count // len(task.users)
    messages: list[Message] = []
    for source, preference in task.users:
        found = rows(source)
        kept = [index for index, row in enumerate(found) if source.article(row) is not None]
        generator.shuffle(kept)
        for index in kept[:share]:
            article = source.article(found[index]) or ""
            messages.append(Message(source.name, preference, article.strip(), row=index))
    generator.shuffle(messages)
    return messages
