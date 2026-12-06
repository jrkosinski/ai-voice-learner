"""Mining a repo's history into a private eval set: edits to learn from, curated pairs to test."""

import json
from pathlib import Path

import pytest

import mine_edits
from mining_repo import Repo
from voice_eval.mining.mine import mine
from voice_eval.mining.sanitize import PLACEHOLDER

PATTERNS = "Branding/EditPatterns.md"
TERMS = ["Acme"]

DRAFT = (
    "# Rollout\n\n"
    "Acme will genuinely ship the new portal in March.\n\n"
    "The team owns the rollout and reports weekly.\n\n"
    "Acme's legal review is the only open item.\n"
)
EDITED = (
    "# Rollout\n\n"
    "Acme will ship the new portal in March.\n\n"
    "The squad owns the rollout and reports weekly.\n\n"
    "The legal review is the only open item.\n"
)
CLAUDES_LATER = EDITED.replace("reports weekly.", "reports weekly to the steering group.") + (
    "\nA new section Claude added.\n"
)
PATTERNS_TEXT = """\
## Fewer Words

**Mine:** "The team will genuinely deliver it."

**John's:** "The team will deliver it."

**Mine:** "Acme owns it, and nothing else does."

**John's:** "Acme owns it."
"""


def make_repo(root: Path) -> Repo:
    repo = Repo(root)
    repo.commit(
        {"Projects/Acme Plan/rollout.md": DRAFT, PATTERNS: PATTERNS_TEXT}, "draft", claude=True
    )
    repo.commit({"Projects/Acme Plan/rollout.md": EDITED}, "my edits")
    repo.commit({"Projects/Acme Plan/rollout.md": CLAUDES_LATER}, "more", claude=True)
    repo.commit({"INDEX.md": "generated\n"}, "index")
    return repo


def test_the_history_gives_the_persons_edits_and_the_patterns_give_the_test(tmp_path: Path) -> None:
    make_repo(tmp_path / "repo")
    mined = mine(tmp_path / "repo", patterns=PATTERNS, exclude=["INDEX.md"], terms=TERMS)
    assert [(pair.before, pair.after) for pair in mined.train] == [
        (
            f"{PLACEHOLDER} will genuinely ship the new portal in March.",
            f"{PLACEHOLDER} will ship the new portal in March.",
        ),
        (
            "The team owns the rollout and reports weekly.",
            "The squad owns the rollout and reports weekly.",
        ),
    ]
    assert [(pair.before, pair.after) for pair in mined.test] == [
        ("The team will genuinely deliver it.", "The team will deliver it."),
        (f"{PLACEHOLDER} owns it, and nothing else does.", f"{PLACEHOLDER} owns it."),
    ]
    train = mined.train[0]
    assert (train.channel, train.context["source"], train.context["path"]) == (
        "file_edit",
        "history",
        f"Projects/{PLACEHOLDER} Plan/rollout.md",
    )
    assert mined.test[0].context == {"source": "patterns", "section": "Fewer Words"}
    assert mined.report.dropped_for_mentions == 1
    assert mined.report.by_claude == 1


def test_nothing_mined_names_a_kept_out_term(tmp_path: Path) -> None:
    make_repo(tmp_path / "repo")
    mined = mine(tmp_path / "repo", patterns=PATTERNS, exclude=[], terms=TERMS)
    for pair in [*mined.train, *mined.test]:
        text = json.dumps([pair.before, pair.after, dict(pair.context)]).lower()
        assert "acme" not in text


def test_a_mined_pair_holding_a_test_pair_is_left_out_of_training(tmp_path: Path) -> None:
    repo = Repo(tmp_path / "repo")
    patterns = '## P\n\n**Mine:** "We will genuinely ship."\n\n**John\'s:** "We will ship."\n'
    repo.commit({"a.md": "So we will genuinely ship.\n", PATTERNS: patterns}, "draft")
    repo.commit({"a.md": "So we will ship.\n"}, "edit")
    mined = mine(tmp_path / "repo", patterns=PATTERNS, exclude=[], terms=[])
    assert (mined.train, len(mined.test), mined.report.overlapping_test) == ([], 1, 1)


def test_the_command_writes_both_sets_and_a_report_outside_the_repo(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    make_repo(tmp_path / "repo")
    kept_out = tmp_path / "kept-out.txt"
    kept_out.write_text("# private\nAcme\n")
    out = tmp_path / "set"
    args = ["--repo", str(tmp_path / "repo"), "--patterns", PATTERNS, "--exclude", "INDEX.md"]
    assert mine_edits.main([*args, "--kept-out", str(kept_out), "--out", str(out)]) == 0
    assert len((out / "train.jsonl").read_text().splitlines()) == 2
    assert len((out / "test.jsonl").read_text().splitlines()) == 2
    assert "Kept, swaps and cuts" in (out / "report.md").read_text()
    said = capsys.readouterr().out
    assert "2 training pairs, 2 test pairs" in said
    assert "acme" not in said.lower()
    assert mine_edits.main([*args, "--kept-out", str(kept_out), "--out", str(out)]) == 0
    assert len((out / "train.jsonl").read_text().splitlines()) == 2
    assert not list(out.glob(".*"))


def test_the_command_wont_run_without_the_kept_out_list(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    make_repo(tmp_path / "repo")
    args = ["--repo", str(tmp_path / "repo"), "--kept-out", str(tmp_path / "missing.txt")]
    assert mine_edits.main([*args, "--out", str(tmp_path / "set")]) == 1
    assert "kept out" in capsys.readouterr().err
    assert not (tmp_path / "set").exists()


def test_the_set_goes_in_the_users_data_folder_by_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert mine_edits.default_out() == tmp_path / "ai-voice-learner" / "evals" / "past-edits"
    monkeypatch.delenv("XDG_DATA_HOME")
    assert mine_edits.default_out() == (
        Path.home() / ".local" / "share" / "ai-voice-learner" / "evals" / "past-edits"
    )


def test_without_a_patterns_file_there_is_no_test_set(tmp_path: Path) -> None:
    make_repo(tmp_path / "repo")
    mined = mine(tmp_path / "repo", patterns=None, exclude=[], terms=TERMS)
    assert (len(mined.train), mined.test) == (2, [])


def test_the_same_edit_twice_is_one_pair_and_so_is_a_curated_pair_kept_across_versions(
    tmp_path: Path,
) -> None:
    repo = Repo(tmp_path / "repo")
    patterns = '## P\n\n**Mine:** "Acme genuinely ships."\n\n**John\'s:** "We ship."\n'
    kept = '## P\n\n**Mine:** "It is genuinely done."\n\n**John\'s:** "It is done."\n'
    repo.commit({"a.md": "We will genuinely go.\n", "b.md": "We will genuinely go.\n"}, "draft")
    repo.commit({"a.md": "We will go.\n", "b.md": "We will go.\n", PATTERNS: kept}, "edit")
    repo.commit({PATTERNS: kept + "\n" + patterns}, "more patterns")
    mined = mine(tmp_path / "repo", patterns=PATTERNS, exclude=[], terms=TERMS)
    assert [(pair.before, pair.after) for pair in mined.train] == [
        ("We will genuinely go.", "We will go.")
    ]
    assert [(pair.before, pair.after) for pair in mined.test] == [
        ("It is genuinely done.", "It is done.")
    ]
    assert (mined.report.curated, mined.report.dropped_for_mentions) == (2, 1)


def kept_out_file(path: Path, text: str = "Acme\n") -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_a_side_branchs_edits_and_its_merge_arent_the_writers(tmp_path: Path) -> None:
    repo = Repo(tmp_path / "repo")
    repo.commit({"a.md": "It is the only open item left.\n\nWe will deliver it soon.\n"}, "base")
    repo.switch("side", new=True)
    repo.commit(
        {"a.md": "It is the single open item left.\n\nWe will deliver it soon.\n"}, "c", claude=True
    )
    repo.switch("main")
    repo.commit({"a.md": "It is the only open item left.\n\nWe deliver it soon.\n"}, "mine")
    repo.merge("side")
    mined = mine(tmp_path / "repo", patterns=None, exclude=[], terms=[])
    assert [(pair.before, pair.after) for pair in mined.train] == [
        ("We will deliver it soon.", "We deliver it soon.")
    ]
    assert mined.report.merges == 1


def test_a_run_again_holds_only_what_this_run_found(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "repo")
    out = tmp_path / "set"
    args = ["--repo", str(tmp_path / "repo"), "--patterns", PATTERNS, "--out", str(out)]
    assert mine_edits.main([*args, "--kept-out", str(kept_out_file(tmp_path / "k.txt"))]) == 0
    patterns = (
        PATTERNS_TEXT
        + '\n**Mine:** "The team owns the rollout"\n\n**John\'s:** "The squad owns the rollout"\n'
    )
    repo.commit({PATTERNS: patterns}, "a new curated pair")
    terms = kept_out_file(tmp_path / "k2.txt", "Acme\nsquad\n")
    assert mine_edits.main([*args, "--kept-out", str(terms)]) == 0
    train = (out / "train.jsonl").read_text()
    assert "The squad owns" not in train
    assert len(train.splitlines()) == 1


def test_an_empty_side_or_a_short_line_leaves_training_alone(tmp_path: Path) -> None:
    repo = Repo(tmp_path / "repo")
    patterns = (
        '## P\n\n**Mine:** "Cut this whole sentence."\n\n**John\'s:** ""\n\n'
        '**Mine:** "We will"\n\n**John\'s:** "We"\n'
    )
    repo.commit({"a.md": "We will genuinely ship it soon.\n", PATTERNS: patterns}, "draft")
    repo.commit({"a.md": "We will ship it soon.\n"}, "edit")
    mined = mine(tmp_path / "repo", patterns=PATTERNS, exclude=[], terms=[])
    assert [(pair.before, pair.after) for pair in mined.train] == [
        ("We will genuinely ship it soon.", "We will ship it soon.")
    ]
    assert mined.report.overlapping_test == 0


def test_a_folder_inside_the_repo_mines_the_whole_repo(tmp_path: Path) -> None:
    make_repo(tmp_path / "repo")
    mined = mine(tmp_path / "repo" / "Projects", patterns=PATTERNS, exclude=[], terms=TERMS)
    assert (len(mined.train), len(mined.test)) == (2, 2)


@pytest.mark.parametrize("form", ["./{p}", "{root}/{p}"], ids=["dotted", "absolute"])
def test_the_patterns_path_is_read_the_same_whatever_its_form(tmp_path: Path, form: str) -> None:
    repo = make_repo(tmp_path / "repo")
    repo.commit({PATTERNS: PATTERNS_TEXT + "\nA note on these pairs written out here.\n"}, "note")
    repo.commit({PATTERNS: PATTERNS_TEXT + "\nA note on these pairs written out.\n"}, "edit it")
    patterns = form.format(p=PATTERNS, root=tmp_path / "repo")
    mined = mine(tmp_path / "repo", patterns=patterns, exclude=[], terms=TERMS)
    assert (len(mined.train), len(mined.test)) == (2, 2)


def test_a_patterns_file_the_repo_doesnt_track_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    make_repo(tmp_path / "repo")
    args = [
        "--repo",
        str(tmp_path / "repo"),
        "--patterns",
        "Nowhere.md",
        "--out",
        str(tmp_path / "s"),
    ]
    assert mine_edits.main([*args, "--kept-out", str(kept_out_file(tmp_path / "k.txt"))]) == 1
    assert "isn't tracked" in capsys.readouterr().err


@pytest.mark.parametrize(
    "where", ["inside", "other repo"], ids=["inside the mined repo", "inside another repo"]
)
def test_the_set_is_never_written_inside_a_repo(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], where: str
) -> None:
    make_repo(tmp_path / "repo")
    Repo(tmp_path / "other").commit({"x.md": "x\n"}, "other")
    out = tmp_path / ("repo/sub/set" if where == "inside" else "other/set")
    args = ["--repo", str(tmp_path / "repo" / "Projects"), "--out", str(out)]
    assert mine_edits.main([*args, "--kept-out", str(kept_out_file(tmp_path / "k.txt"))]) == 1
    assert "inside a git repo" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("text", ["", "# only a comment\n\n"], ids=["empty", "comments"])
def test_a_kept_out_list_with_no_terms_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], text: str
) -> None:
    make_repo(tmp_path / "repo")
    args = ["--repo", str(tmp_path / "repo"), "--out", str(tmp_path / "set")]
    assert mine_edits.main([*args, "--kept-out", str(kept_out_file(tmp_path / "k.txt", text))]) == 1
    assert "no terms" in capsys.readouterr().err


def test_a_byte_order_mark_doesnt_hide_the_first_term(tmp_path: Path) -> None:
    make_repo(tmp_path / "repo")
    kept_out = tmp_path / "k.txt"
    kept_out.write_bytes("﻿Acme\n".encode())
    args = ["--repo", str(tmp_path / "repo"), "--out", str(tmp_path / "set")]
    assert mine_edits.main([*args, "--kept-out", str(kept_out)]) == 0
    assert "acme" not in (tmp_path / "set" / "train.jsonl").read_text().lower()
