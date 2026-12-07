"""Reading a before and an after for learning: from two files, or a git ref and the file now."""

from pathlib import Path

import pytest

from mining_repo import Repo
from voice_learner.adapters.before_after import from_files, from_git
from voice_learner.core.learning import LearningError


def test_two_files_are_read_as_the_before_and_the_after(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("Before.\n", encoding="utf-8")
    (tmp_path / "b.md").write_text("After.\n", encoding="utf-8")
    before, after, context = from_files(tmp_path / "a.md", tmp_path / "b.md")
    assert (before, after) == ("Before.\n", "After.\n")
    assert context == {
        "before": str((tmp_path / "a.md").resolve()),
        "after": str((tmp_path / "b.md").resolve()),
    }


def test_a_file_that_isnt_there_is_a_learning_error(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("Before.\n", encoding="utf-8")
    with pytest.raises(LearningError, match=r"b\.md"):
        from_files(tmp_path / "a.md", tmp_path / "b.md")


def test_a_file_that_isnt_text_is_a_learning_error(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_bytes(b"\xff\xfe\x00")
    (tmp_path / "b.md").write_text("After.\n", encoding="utf-8")
    with pytest.raises(LearningError, match="UTF-8"):
        from_files(tmp_path / "a.md", tmp_path / "b.md")


def test_a_git_ref_gives_the_before_and_the_work_tree_the_after(tmp_path: Path) -> None:
    repo = Repo(tmp_path / "repo")
    commit = repo.commit({"notes/a.md": "As drafted.\n"}, "the draft")
    (tmp_path / "repo" / "notes" / "a.md").write_text("As edited.\n", encoding="utf-8")
    before, after, context = from_git(tmp_path / "repo", "notes/a.md", "HEAD")
    assert (before, after) == ("As drafted.\n", "As edited.\n")
    assert context == {"path": "notes/a.md", "commit": commit}
    assert from_git(tmp_path / "repo", "notes/a.md", commit)[2] == context


def test_a_ref_git_cant_find_is_a_learning_error(tmp_path: Path) -> None:
    repo = Repo(tmp_path / "repo")
    repo.commit({"a.md": "x\n"}, "one")
    with pytest.raises(LearningError, match="no-such-ref"):
        from_git(tmp_path / "repo", "a.md", "no-such-ref")


def test_a_ref_that_looks_like_an_option_is_refused(tmp_path: Path) -> None:
    repo = Repo(tmp_path / "repo")
    repo.commit({"a.md": "x\n"}, "one")
    with pytest.raises(LearningError, match="isn't a ref"):
        from_git(tmp_path / "repo", "a.md", "--output=out")
    assert not list((tmp_path / "repo").glob("out*"))


def test_no_git_is_a_learning_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = Repo(tmp_path / "repo")
    repo.commit({"a.md": "x\n"}, "one")
    monkeypatch.setenv("PATH", str(tmp_path / "nowhere"))
    with pytest.raises(LearningError, match="git"):
        from_git(tmp_path / "repo", "a.md", "HEAD")
