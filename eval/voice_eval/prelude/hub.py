"""Reading PRELUDE's sources: data sets from Hugging Face, and the Elsevier corpus from its zip.

Hugging Face data sets go through the `datasets` package (the `eval` dependency group), which keeps
its own cache. A data file on the Hub is downloaded into the Hub's cache first: loaded from there,
it loads with the Hub switched off (`HF_HUB_OFFLINE`), as every other source does once it's cached.
The Elsevier corpus is a zip of about a gigabyte, downloaded once into the cache folder, with curl
where it's installed, and read in place. A download that isn't a whole zip is thrown away, and the
next run downloads it again. Its loading script split the corpus by the order a folder listing gave,
which isn't fixed; here the papers are in order of name, and the training split is the first 80% of
them, as the script took it.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import subprocess
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path, PurePosixPath
from typing import Any, cast

from voice_eval.prelude.sources import Row, Source

TIMEOUT = 60
# The longest curl takes over a download: less than the workflow gives the step that downloads.
LONGEST = 2 * 3600
# A download through Python says what it's for.
USER_AGENT = "ai-voice-learner-eval (+https://github.com/jrkosinski/ai-voice-learner)"


def cache_folder() -> Path:
    """Where downloads are kept: the user's cache folder, as XDG has it."""
    root = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(root) / "ai-voice-learner"


def download(url: str, target: Path) -> None:
    """Download a file whole: into a temporary file beside the target, then renamed to it.

    Each download has a temporary file of its own. Two runs downloading at once each rename a
    whole file into place, and the last one wins. It goes through the `curl` program when the
    machine has it: the Elsevier corpus's host turns other clients away, Python's own requests
    among them, whatever they call themselves. Without curl, Python downloads it, naming the eval,
    and a refusal says to install curl.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{secrets.token_hex(4)}.part")
    try:
        curl = shutil.which("curl")
        if curl is not None:
            _curl(curl, url, temporary)
        else:
            _python(url, temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def _python(url: str, temporary: Path) -> None:
    """Download with Python's own requests."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with (
            urllib.request.urlopen(request, timeout=TIMEOUT) as response,
            temporary.open("wb") as file,
        ):
            shutil.copyfileobj(response, file)
    except urllib.error.HTTPError as error:
        error.close()  # it holds the response open
        if error.code == 403:
            message = f"{url} turned Python's request away: install curl, and the download uses it"
            raise OSError(message) from error
        raise


def _curl(curl: str, url: str, temporary: Path) -> None:
    """Download with curl, giving up when it can't connect, slows to a crawl or runs too long.

    It reads none of the user's curl settings (`--disable`, which has to come first), and takes the
    URL as it is, with no globbing.
    """
    command = [
        curl,
        "--disable",
        "--globoff",
        "--fail",
        "--location",
        "--silent",
        "--show-error",
        "--connect-timeout",
        str(TIMEOUT),
        "--speed-limit",
        "1000",
        "--speed-time",
        "120",
        "--max-time",
        str(LONGEST),
        "--output",
        str(temporary),
        "--url",
        url,
    ]
    try:
        subprocess.run(
            command, check=True, capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
    except subprocess.CalledProcessError as error:
        raise OSError(f"curl couldn't download {url}: {error.stderr.strip()}") from error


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
        import huggingface_hub  # comes with datasets

        owner, name, filename = source.where.removeprefix("hf://datasets/").split("/", 2)
        local = huggingface_hub.hf_hub_download(
            repo_id=f"{owner}/{name}", filename=filename, repo_type="dataset"
        )
        found = datasets.load_dataset("json", data_files=local, split="train")
    elif source.config is None:
        found = datasets.load_dataset(source.where, split="train")
    else:
        found = datasets.load_dataset(source.where, source.config, split="train")
    return cast(Sequence[Row], found)


def _papers(source: Source, cache: Path, fetch: Callable[[str, Path], None]) -> list[Row]:
    archive = cache / f"{source.name}.zip"
    if not zipfile.is_zipfile(archive):
        archive.parent.mkdir(parents=True, exist_ok=True)
        fetch(source.where, archive)
        if not zipfile.is_zipfile(archive):
            archive.unlink(missing_ok=True)
            message = f"{source.where} didn't come down as a whole zip: the next run tries again"
            raise OSError(message)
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
