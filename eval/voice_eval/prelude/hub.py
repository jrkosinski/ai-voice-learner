"""Reading PRELUDE's sources: data sets from Hugging Face, and the Elsevier corpus from its zip.

Hugging Face data sets go through the `datasets` package (the `eval` dependency group), which
keeps its own cache. The Elsevier corpus is a zip of about a gigabyte, downloaded once into the
cache folder and read in place. Its loading script split the corpus by the order a folder listing
gave, which isn't fixed; here the papers are in order of name, and the training split is the first
80% of them, as the script took it.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import urllib.request
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path, PurePosixPath
from typing import Any, cast

from voice_eval.prelude.sources import Row, Source

TIMEOUT = 60


def cache_folder() -> Path:
    """Where downloads are kept: the user's cache folder, as XDG has it."""
    root = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(root) / "ai-voice-learner"


def download(url: str, target: Path) -> None:
    """Download a file whole: into a temporary file beside the target, then renamed to it.

    Each download has a temporary file of its own. Two runs downloading at once each rename a
    whole file into place, and the last one wins.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{secrets.token_hex(4)}.part")
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT) as response, temporary.open("wb") as file:
            shutil.copyfileobj(response, file)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def rows(
    source: Source,
    *,
    cache: Path | None = None,
    fetch: Callable[[str, Path], None] = download,
) -> Sequence[Row]:
    """Every row of the source's training split, in its own order."""
    if source.where.startswith("https://"):
        return _papers(source, cache or cache_folder(), fetch)
    import datasets  # the eval group's; the package's own tests never need it

    if source.where.startswith("hf://"):
        found = datasets.load_dataset("json", data_files=source.where, split="train")
    elif source.config is None:
        found = datasets.load_dataset(source.where, split="train")
    else:
        found = datasets.load_dataset(source.where, source.config, split="train")
    return cast(Sequence[Row], found)


def _papers(source: Source, cache: Path, fetch: Callable[[str, Path], None]) -> list[Row]:
    archive = cache / f"{source.name}.zip"
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        fetch(source.where, archive)
    with zipfile.ZipFile(archive) as corpus:
        names = sorted(
            name
            for name in corpus.namelist()
            if PurePosixPath(name).parent.name == "json" and name.endswith(".json")
        )
        return [_paper(json.loads(corpus.read(name))) for name in names[: len(names) * 80 // 100]]


def _paper(data: dict[str, Any]) -> Row:
    highlights = sorted(data.get("author_highlights", []), key=lambda part: part["startOffset"])
    return {
        "title": data["metadata"]["title"],
        "abstract": data.get("abstract", ""),
        "author_highlights": [part["sentence"] for part in highlights],
    }
