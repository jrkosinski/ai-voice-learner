"""Reading PRELUDE's sources: from Hugging Face, and the Elsevier corpus from its zip."""

import io
import json
import re
import shutil
import sys
import types
import urllib.error
import urllib.request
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


@pytest.fixture(params=["curl", "python"])
def downloader(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """Each test of a download runs with curl, when the machine has it, and with Python's own."""
    if request.param == "python":
        monkeypatch.setattr(shutil, "which", lambda _name: None)
    elif shutil.which("curl") is None:
        pytest.skip("no curl on this machine")
    return str(request.param)


@pytest.mark.usefixtures("downloader")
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


@pytest.mark.usefixtures("downloader")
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


def test_a_download_through_python_names_itself(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sent: list[tuple[urllib.request.Request, float]] = []

    def urlopen(request: urllib.request.Request, timeout: float) -> io.BytesIO:
        sent.append((request, timeout))
        return io.BytesIO(b"data")

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    hub.download("https://example.com/corpus.zip", tmp_path / "corpus.zip")
    assert sent[0][0].get_header("User-agent") == hub.USER_AGENT
    assert sent[0][1] == hub.TIMEOUT
    assert (tmp_path / "corpus.zip").read_bytes() == b"data"


def fake_curl(folder: Path, code: int, said: bytes) -> str:
    """A curl that writes what it's given to stderr and fails with the code."""
    script = folder / "curl"
    script.write_text(
        f"#!{sys.executable}\nimport sys\nsys.stderr.buffer.write({said!r})\nsys.exit({code})\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return str(script)


@pytest.mark.usefixtures("downloader")
def test_a_url_with_brackets_is_downloaded_as_it_is(tmp_path: Path) -> None:
    source = tmp_path / "paper[1].bin"
    source.write_bytes(b"data")
    hub.download(f"file://{source}", tmp_path / "cache" / "file.zip")
    assert (tmp_path / "cache" / "file.zip").read_bytes() == b"data"


def test_curl_reads_none_of_the_users_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    if shutil.which("curl") is None:
        pytest.skip("no curl on this machine")
    home = tmp_path / "home"
    home.mkdir()
    (home / ".curlrc").write_text(f"output-dir = {tmp_path / 'elsewhere'}\n", encoding="utf-8")
    for variable in ("CURL_HOME", "XDG_CONFIG_HOME", "HOME"):
        monkeypatch.setenv(variable, str(home))
    source = tmp_path / "source.bin"
    source.write_bytes(b"data")
    hub.download(source.as_uri(), tmp_path / "cache" / "file.zip")
    assert (tmp_path / "cache" / "file.zip").read_bytes() == b"data"


def test_a_stall_through_curl_is_an_error_with_curls_reason(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    curl = fake_curl(tmp_path, 28, b"curl: (28) Operation too slow.")
    monkeypatch.setattr(shutil, "which", lambda _name: curl)
    with pytest.raises(OSError, match=r"couldn't download .* Operation too slow"):
        hub.download("https://example.com/corpus.zip", tmp_path / "cache" / "corpus.zip")
    assert list((tmp_path / "cache").iterdir()) == []


def test_curls_reason_comes_through_in_bytes_that_arent_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    curl = fake_curl(tmp_path, 22, b"curl: (22) " + bytes([255]))
    monkeypatch.setattr(shutil, "which", lambda _name: curl)
    with pytest.raises(OSError, match=r"couldn't download .*\(22\)"):
        hub.download("https://example.com/corpus.zip", tmp_path / "corpus.zip")


@pytest.mark.parametrize(
    ("status", "reason", "said"), [(403, "Forbidden", "install curl"), (500, "Error", "Error")]
)
def test_a_download_through_python_turned_away_says_why(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, status: int, reason: str, said: str
) -> None:
    def urlopen(request: urllib.request.Request, **_kwargs: object) -> io.BytesIO:
        raise urllib.error.HTTPError(request.full_url, status, reason, {}, None)  # type: ignore[arg-type]

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    with pytest.raises(OSError, match=said):
        hub.download("https://example.com/corpus.zip", tmp_path / "corpus.zip")


def test_a_corpus_that_isnt_a_whole_zip_is_thrown_away(tmp_path: Path) -> None:
    whole = corpus(tmp_path / "source.zip").read_bytes()
    broken = tmp_path / "broken.zip"
    broken.write_bytes(whole[: len(whole) // 2])
    fetched: list[str] = []
    with pytest.raises(OSError, match="whole zip"):
        hub.rows(CCBY, cache=tmp_path / "cache", fetch=copier(broken, fetched))
    assert list((tmp_path / "cache").iterdir()) == []
    rows = hub.rows(CCBY, cache=tmp_path / "cache", fetch=copier(tmp_path / "source.zip", fetched))
    assert len(rows) == 8
    assert len(fetched) == 2


def test_a_broken_corpus_left_in_the_cache_is_downloaded_again(tmp_path: Path) -> None:
    corpus(tmp_path / "source.zip")
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache" / f"{CCBY.name}.zip").write_bytes(b"<html>a challenge page</html>")
    fetched: list[str] = []
    rows = hub.rows(CCBY, cache=tmp_path / "cache", fetch=copier(tmp_path / "source.zip", fetched))
    assert (len(rows), fetched) == (8, [CCBY.where])


def test_the_workflow_gives_a_download_longer_than_curl_takes() -> None:
    workflow = Path(__file__).parents[1] / ".github" / "workflows" / "eval.yml"
    steps = workflow.read_text(encoding="utf-8").split("\n      - ")
    step = next(step for step in steps if step.startswith("name: Download the task's sources"))
    minutes = re.search(r"\n        timeout-minutes: (\d+)\n", step)
    assert minutes is not None
    assert int(minutes.group(1)) * 60 > hub.LONGEST
