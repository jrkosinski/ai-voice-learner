"""Reading PRELUDE's sources: from Hugging Face, and the Elsevier corpus from its zip."""

import json
import sys
import types
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from voice_eval.prelude import hub
from voice_eval.prelude.sources import ARXIV, CCBY, CNN_DAILYMAIL, SLF5K

Loader = Callable[..., list[dict[str, str]]]


@pytest.fixture
def loads(monkeypatch: pytest.MonkeyPatch) -> list[tuple[tuple[Any, ...], dict[str, Any]]]:
    """Stand in for the `datasets` package, keeping every load asked of it."""
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def load_dataset(*args: Any, **kwargs: Any) -> list[dict[str, str]]:
        calls.append((args, kwargs))
        return [{"article": "x"}]

    def hf_hub_download(**kwargs: Any) -> str:
        calls.append((("download",), kwargs))
        return "/cache/train.jsonl"

    module = types.ModuleType("datasets")
    module.load_dataset = load_dataset  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", module)
    hub_module = types.ModuleType("huggingface_hub")
    hub_module.hf_hub_download = hf_hub_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub_module)
    return calls


def test_a_dataset_on_the_hub_is_loaded_by_name_and_config(
    loads: list[tuple[tuple[Any, ...], dict[str, Any]]],
) -> None:
    assert hub.rows(CNN_DAILYMAIL) == [{"article": "x"}]
    assert loads == [(("abisee/cnn_dailymail", "3.0.0"), {"split": "train"})]


def test_a_dataset_with_one_configuration_is_loaded_by_name_alone(
    loads: list[tuple[tuple[Any, ...], dict[str, Any]]],
) -> None:
    hub.rows(ARXIV)
    assert loads == [(("CShorten/ML-ArXiv-Papers",), {"split": "train"})]


def test_downloads_go_in_the_users_cache_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert hub.cache_folder() == tmp_path / "ai-voice-learner"
    monkeypatch.delenv("XDG_CACHE_HOME")
    assert hub.cache_folder() == Path.home() / ".cache" / "ai-voice-learner"


def test_a_data_file_on_the_hub_is_downloaded_to_its_cache_and_loaded_as_json_lines(
    loads: list[tuple[tuple[Any, ...], dict[str, Any]]],
) -> None:
    hub.rows(SLF5K)
    assert loads == [
        (
            ("download",),
            {"repo_id": "JeremyAlain/SLF5K", "filename": "train.jsonl", "repo_type": "dataset"},
        ),
        (("json",), {"data_files": "/cache/train.jsonl", "split": "train"}),
    ]


def paper(number: int, *, highlights: bool = True, abstract: bool = True) -> dict[str, Any]:
    data: dict[str, Any] = {
        "docId": str(number),
        "metadata": {"title": f"Paper {number}"},
        "body_text": [{"sentence": "Body.", "secId": "1", "startOffset": 0}],
    }
    if abstract:
        data["abstract"] = f"Abstract {number}."
    if highlights:
        data["author_highlights"] = [
            {"sentence": "Second.", "startOffset": 9},
            {"sentence": "First.", "startOffset": 0},
        ]
    return data


def corpus(path: Path) -> Path:
    """A small copy of the Elsevier corpus's zip: ten papers, listed out of order."""
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("corpus/README.txt", "not a paper")
        for number in reversed(range(10)):
            data = paper(number, highlights=number != 1, abstract=number != 2)
            archive.writestr(f"corpus/json/p{number}.json", json.dumps(data))
    return path


def copier(source: Path, fetched: list[str]) -> Callable[[str, Path], None]:
    def fetch(url: str, target: Path) -> None:
        fetched.append(url)
        target.write_bytes(source.read_bytes())

    return fetch


def test_the_elsevier_corpus_is_read_from_its_zip_as_its_dataset_script_split_it(
    tmp_path: Path,
) -> None:
    fetched: list[str] = []
    fetch = copier(corpus(tmp_path / "source.zip"), fetched)
    rows = hub.rows(CCBY, cache=tmp_path / "cache", fetch=fetch)
    assert fetched == [CCBY.where]
    assert [row["title"] for row in rows] == [f"Paper {n}" for n in range(8)]
    assert rows[0] == {
        "title": "Paper 0",
        "abstract": "Abstract 0.",
        "author_highlights": ["First.", "Second."],
    }
    assert (rows[1]["author_highlights"], rows[2]["abstract"]) == ([], "")


def test_the_elsevier_zip_is_downloaded_once(tmp_path: Path) -> None:
    fetched: list[str] = []
    fetch = copier(corpus(tmp_path / "source.zip"), fetched)
    hub.rows(CCBY, cache=tmp_path / "cache", fetch=fetch)
    hub.rows(CCBY, cache=tmp_path / "cache", fetch=fetch)
    assert len(fetched) == 1


def test_a_download_lands_whole_or_not_at_all(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"data")
    target = tmp_path / "cache" / "file.zip"
    hub.download(source.as_uri(), target)
    assert target.read_bytes() == b"data"
    assert sorted(path.name for path in target.parent.iterdir()) == ["file.zip"]
    with pytest.raises(OSError, match="missing"):
        hub.download((tmp_path / "missing").as_uri(), tmp_path / "cache" / "other.zip")
    assert sorted(path.name for path in target.parent.iterdir()) == ["file.zip"]


def test_a_download_leaves_another_downloads_file_alone(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"data")
    target = tmp_path / "cache" / "file.zip"
    target.parent.mkdir()
    elsewhere = target.parent / ".file.zip.part"
    elsewhere.write_bytes(b"another run's half")
    hub.download(source.as_uri(), target)
    assert elsewhere.read_bytes() == b"another run's half"
    assert target.read_bytes() == b"data"
