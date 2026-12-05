"""PRELUDE's data sources: where each is read from now, and how one of its rows becomes an article.

Each row function returns the article as PRELUDE built it, or None for a row PRELUDE dropped.
Three sources are read from somewhere new. SLF5K and the Elsevier corpus had loading scripts,
which Hugging Face no longer runs: SLF5K's data file is read directly, and the Elsevier corpus from
the zip its script downloaded. PRELUDE's 2022 dump of Simple English Wikipedia is gone, and the
2023 one takes its place, with the same filter on length.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

Row = Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class Source:
    """One of PRELUDE's sources of articles.

    `where` is a data set on Hugging Face, a data file on it (`hf://...`), or the URL of a zip.
    `config` names the data set's configuration, when it has more than one.
    """

    name: str
    where: str
    article: Callable[[Row], str | None]
    config: str | None = None


def _field(name: str) -> Callable[[Row], str | None]:
    def article(row: Row) -> str | None:
        return str(row[name])

    return article


def _wikipedia(row: Row) -> str | None:
    text = str(row["text"])
    return text if 500 < len(text.split()) < 700 else None


def _ccby(row: Row) -> str | None:
    if not row["author_highlights"]:
        return None
    return (
        f" My title: {row['title']}. My abstract: {row['abstract']}"
        f" My highlights: {'. '.join(row['author_highlights'])}"
    )


def _ampere(row: Row) -> str | None:
    return " ".join(row["text"])


def _paper_tweet(row: Row) -> str | None:
    # PRELUDE's own cut: from after the first quote mark to two characters before the last one.
    text = str(row["text"])
    if "[" in text or '"' not in text:
        return None
    return text[text.index('"') + 1 : text.rfind('"') - 2]


CNN_DAILYMAIL = Source("cnn_dailymail", "abisee/cnn_dailymail", _field("article"), config="3.0.0")
SLF5K = Source("slf5k", "hf://datasets/JeremyAlain/SLF5K/train.jsonl", _field("post"))
WIKIPEDIA = Source("wikipedia", "wikimedia/wikipedia", _wikipedia, config="20231101.simple")
ARXIV = Source("CShorten/ML-ArXiv-Papers", "CShorten/ML-ArXiv-Papers", _field("abstract"))
IMDB = Source("imdb", "stanfordnlp/imdb", _field("text"), config="plain_text")
CCBY = Source(
    "ccby",
    "https://data.mendeley.com/public-files/datasets/zm33cdndxs/files/"
    "4e03ae48-04a7-44d4-b103-ce73e548679c/file_downloaded",
    _ccby,
)
AMPERE = Source("ampere", "launch/ampere", _ampere)
PAPER_TWEET = Source("paper_tweet", "nitsanb/paper_tweet", _paper_tweet)
