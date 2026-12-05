"""PRELUDE's data sources: where each is read from, and how one of its rows becomes an article."""

import pytest

from voice_eval.prelude.sources import (
    AMPERE,
    ARXIV,
    CCBY,
    CNN_DAILYMAIL,
    IMDB,
    PAPER_TWEET,
    SLF5K,
    WIKIPEDIA,
)


def test_each_source_is_read_from_where_it_lives_now() -> None:
    assert (CNN_DAILYMAIL.where, CNN_DAILYMAIL.config) == ("abisee/cnn_dailymail", "3.0.0")
    assert SLF5K.where == "hf://datasets/JeremyAlain/SLF5K/train.jsonl"
    assert (WIKIPEDIA.where, WIKIPEDIA.config) == ("wikimedia/wikipedia", "20231101.simple")
    assert ARXIV.where == "CShorten/ML-ArXiv-Papers"
    assert (IMDB.where, IMDB.config) == ("stanfordnlp/imdb", "plain_text")
    assert CCBY.where.startswith("https://data.mendeley.com/")
    assert AMPERE.where == "launch/ampere"
    assert PAPER_TWEET.where == "nitsanb/paper_tweet"


def test_the_plain_sources_take_one_field() -> None:
    assert CNN_DAILYMAIL.article({"article": "A story."}) == "A story."
    assert SLF5K.article({"post": "A post."}) == "A post."
    assert ARXIV.article({"abstract": "An abstract."}) == "An abstract."
    assert IMDB.article({"text": "A review."}) == "A review."


@pytest.mark.parametrize(("words", "kept"), [(500, False), (501, True), (699, True), (700, False)])
def test_wikipedia_keeps_articles_of_500_to_700_words_as_prelude_did(
    words: int, kept: bool
) -> None:
    text = " ".join(["word"] * words)
    assert (WIKIPEDIA.article({"text": text}) == text) is kept


def test_an_elsevier_paper_becomes_its_title_abstract_and_highlights() -> None:
    row = {"title": "T", "abstract": "A.", "author_highlights": ["H one", "H two"]}
    assert CCBY.article(row) == " My title: T. My abstract: A. My highlights: H one. H two"


def test_an_elsevier_paper_without_highlights_is_dropped() -> None:
    assert CCBY.article({"title": "T", "abstract": "A.", "author_highlights": []}) is None


def test_an_ampere_review_joins_its_sentences() -> None:
    assert AMPERE.article({"text": ["One.", "Two."]}) == "One. Two."


@pytest.mark.parametrize(
    ("text", "tweet"),
    [
        ('Summary: "Big news today!" end', "Big news toda"),
        ("Has a [link] in it", None),
        ("No quotes here", None),
    ],
)
def test_a_paper_tweet_is_cut_out_the_way_prelude_cut_it(text: str, tweet: str | None) -> None:
    assert PAPER_TWEET.article({"text": text}) == tweet
