"""PRELUDE's two tasks: their prompts, their users' preferences, and the sample of articles."""

from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from voice_eval.prelude.sources import Source
from voice_eval.prelude.tasks import EMAIL, SUMMARIZATION, TASKS, Message, Task, sample


def test_the_summarization_prompts_are_preludes() -> None:
    assert SUMMARIZATION.prompt.format(article="A.") == (
        "Article:\nA.\nPlease summarize the above article."
    )
    assert SUMMARIZATION.judge.format(article="A.", text="S.", preference="brief") == (
        "Article:\nA.\nSummary:\nS.\nIs the above summary of the above article good for person "
        "who would love to use the following style: brief? Please answer yes or no."
    )
    assert SUMMARIZATION.revise.format(text="S.", preference="brief") == (
        "Summary:\nS.\nAssume that you prefer the following style: brief.\n"
        "Please revise the above summary of an article to meet your style:"
    )


def test_the_email_prompts_are_preludes() -> None:
    assert EMAIL.prompt.format(article="N.") == (
        "Notes:\nN.\nPlease write a short email based on your above notes."
    )
    assert EMAIL.judge.format(article="N.", text="E.", preference="casual") == (
        "Notes:\nN.\nEmail:\nE.\nIs the above email based on the above notes good for a user who "
        "wants the following style: casual? Please answer yes or no."
    )
    assert EMAIL.revise.format(text="E.", preference="casual") == (
        "Email:\nE.\nAssume that you prefer the following style: casual.\n"
        "Please revise the above email to meet your style."
    )


def test_braces_in_an_article_are_text() -> None:
    assert "{x}" in SUMMARIZATION.prompt.format(article="Set {x} to 1.")


def test_each_task_has_preludes_users() -> None:
    assert [(source.name, preference) for source, preference in SUMMARIZATION.users] == [
        (
            "cnn_dailymail",
            "style targeted to young children, storytelling, short sentences, playful language, "
            "interactive, positive",
        ),
        (
            "slf5k",
            "second person narrative, brief, show emotions, invoke personal reflection, immersive",
        ),
        ("wikipedia", "bullet points, parallel structure, brief"),
        (
            "CShorten/ML-ArXiv-Papers",
            "tweet style, simple English, inquisitive, skillful foreshadowing, with emojis",
        ),
        ("imdb", "question answering style"),
    ]
    assert [(source.name, preference) for source, preference in EMAIL.users] == [
        ("slf5k", "informal, conversational, no closing"),
        (
            "ccby",
            "structured, straight to the points, respectful, professional greeting and closing",
        ),
        ("ampere", "casual tone, positive, clear, call to action"),
        ("paper_tweet", "engaging, personalized, professional tone, thankful closing"),
    ]
    assert TASKS == {"summarization": SUMMARIZATION, "email": EMAIL}


def kept(row: Mapping[str, Any]) -> str | None:
    text = row["text"]
    return None if text.startswith("drop") else str(text)


ONE = Source("one", "test/one", kept)
TWO = Source("two", "test/two", kept)
TASK = Task(
    name="test",
    users=((ONE, "brief"), (TWO, "playful")),
    prompt="{article}",
    judge="{article} {text} {preference}",
    revise="{text} {preference}",
)
ROWS: dict[str, list[dict[str, str]]] = {
    "one": [{"text": f" one {n} "} for n in range(20)],
    "two": [{"text": f"two {n}"} for n in range(20)],
}


def rows_of(source: Source) -> Sequence[Mapping[str, Any]]:
    return ROWS[source.name]


def test_a_sample_takes_an_equal_share_from_each_source_with_its_users_preference() -> None:
    messages = sample(TASK, count=10, seed=0, rows=rows_of)
    assert len(messages) == 10
    assert sorted(message.source for message in messages) == ["one"] * 5 + ["two"] * 5
    for message in messages:
        assert message.preference == {"one": "brief", "two": "playful"}[message.source]
        assert message.article == message.article.strip()


def test_a_sample_is_the_same_for_a_seed_and_mixes_the_sources() -> None:
    first = sample(TASK, count=10, seed=3, rows=rows_of)
    assert first == sample(TASK, count=10, seed=3, rows=rows_of)
    assert first != sample(TASK, count=10, seed=4, rows=rows_of)
    sources = [message.source for message in first]
    assert sources != sorted(sources)


def test_a_sample_leaves_out_the_rows_a_source_drops() -> None:
    rows = {"one": [{"text": "drop me"}] * 10 + [{"text": "keep"}], "two": ROWS["two"]}
    messages = sample(TASK, count=4, seed=0, rows=lambda source: rows[source.name])
    kept = [message for message in messages if message.source == "one"]
    assert [(message.article, message.row) for message in kept] == [("keep", 10)]


def test_a_count_that_doesnt_divide_rounds_each_share_down_as_prelude_does() -> None:
    assert len(sample(TASK, count=7, seed=0, rows=rows_of)) == 6


def test_a_count_too_small_for_one_article_per_source_is_refused() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        sample(TASK, count=1, seed=0, rows=rows_of)


def test_a_message_says_where_it_came_from() -> None:
    message = sample(TASK, count=2, seed=0, rows=rows_of)[0]
    assert isinstance(message, Message)
    assert message.source in {"one", "two"}


def test_a_message_names_the_row_its_article_came_from() -> None:
    for message in sample(TASK, count=10, seed=0, rows=rows_of):
        number = int(message.article.split()[1])
        assert message.row == number
