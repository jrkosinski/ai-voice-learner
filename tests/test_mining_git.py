"""Reading a document's history out of git: each version, its time, and whether Claude made it."""

import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from mining_repo import Repo
from voice_eval.mining.git import inside_work_tree, markdown_files, toplevel, versions


def test_every_version_of_a_document_comes_in_order_with_its_time(tmp_path: Path) -> None:
    repo = Repo(tmp_path)
    first = repo.commit({"doc.md": "One.\n"}, "draft", claude=True)
    second = repo.commit({"doc.md": "Two.\n", "other.md": "x\n"}, "edit")
    found = versions(tmp_path, "doc.md")
    assert [(v.commit, v.text, v.by_claude) for v in found] == [
        (first, "One.\n", True),
        (second, "Two.\n", False),
    ]
    assert found[0].time == datetime(2026, 1, 2, 10, tzinfo=UTC)


def test_a_document_deleted_and_written_again_skips_the_deletion(tmp_path: Path) -> None:
    repo = Repo(tmp_path)
    repo.commit({"doc.md": "One.\n"}, "draft")
    repo.commit({"doc.md": None}, "remove")
    repo.commit({"doc.md": "Back.\n"}, "again")
    assert [v.text for v in versions(tmp_path, "doc.md")] == ["One.\n", "Back.\n"]


def test_the_markdown_files_are_those_tracked_now_less_the_excluded(tmp_path: Path) -> None:
    repo = Repo(tmp_path)
    repo.commit(
        {"a.md": "a\n", "notes/b.md": "b\n", "INDEX.md": "i\n", "c.txt": "c\n", "gone.md": "g\n"},
        "files",
    )
    repo.commit({"gone.md": None}, "remove")
    assert markdown_files(tmp_path, exclude=["INDEX.md"]) == ["a.md", "notes/b.md"]


def test_a_side_branch_isnt_in_the_line_and_a_merge_is_marked(tmp_path: Path) -> None:
    repo = Repo(tmp_path)
    repo.commit({"doc.md": "Base.\n"}, "base")
    repo.switch("side", new=True)
    repo.commit({"doc.md": "Side.\n"}, "claude's", claude=True)
    repo.switch("main")
    repo.commit({"other.md": "x\n"}, "elsewhere")
    merged = repo.merge("side")
    found = versions(tmp_path, "doc.md")
    assert [(v.text, v.merge) for v in found] == [("Base.\n", False), ("Side.\n", True)]
    assert found[1].commit == merged


def test_the_log_is_read_without_signatures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = Repo(tmp_path)
    repo.commit({"doc.md": "One.\n"}, "draft")
    seen: list[list[str]] = []
    real = subprocess.run

    def recording(args: list[str], **kwargs: Any) -> Any:
        seen.append(args)
        return real(args, **kwargs)

    monkeypatch.setattr(subprocess, "run", recording)
    versions(tmp_path, "doc.md")
    log = next(args for args in seen if "log" in args)
    assert "--no-show-signature" in log
    assert "log.showSignature=false" in log


def test_the_repos_top_is_found_from_a_folder_inside_it(tmp_path: Path) -> None:
    repo = Repo(tmp_path / "repo")
    repo.commit({"sub/a.md": "a\n"}, "files")
    assert toplevel(tmp_path / "repo" / "sub") == (tmp_path / "repo").resolve()
    assert inside_work_tree(tmp_path / "repo" / "sub" / "new" / "deeper")
    assert not inside_work_tree(tmp_path / "elsewhere")


def test_a_file_inside_a_work_tree_is_inside_it(tmp_path: Path) -> None:
    repo = Repo(tmp_path / "repo")
    repo.commit({"a.md": "a\n"}, "files")
    assert inside_work_tree(tmp_path / "repo" / "a.md")
