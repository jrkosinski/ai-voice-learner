"""A workspace on disk: documents in a folder, each with its baseline in `.voice/` beside it."""

import os
import stat
from datetime import UTC, datetime
from pathlib import Path

import pytest

from fakes import FakeModel
from voice_learner.adapters.workspace_folder import FolderWorkspace
from voice_learner.core.baselines import Baseline, BaselineFormatError, Kind
from voice_learner.core.documents import parse_essence, parse_rules
from voice_learner.core.voice import Settings, Voice
from voice_learner.core.writing import WritingError, draft_into, rewrite_in_place
from voice_learner.ports.workspace import Workspace

WHEN = datetime(2026, 12, 5, 9, 30, tzinfo=UTC)
BASELINE = Baseline(
    kind=Kind.DRAFT,
    voice="default",
    model="m",
    created_at=WHEN,
    source="a status update",
    text="Draft.\n",
)
VOICE = Voice(
    settings=Settings(name="default", cut_pass=False),
    rules=parse_rules("## Fewer Words\n\nSay it.\n"),
    essence=parse_essence(""),
    examples="",
)


def test_it_is_a_workspace(tmp_path: Path) -> None:
    workspace: Workspace = FolderWorkspace(tmp_path)
    assert not workspace.exists("a.md")


def test_keeping_writes_the_document_and_its_baseline_beside_it(tmp_path: Path) -> None:
    workspace = FolderWorkspace(tmp_path)
    workspace.keep("notes/a.md", BASELINE, expected=None)
    assert (tmp_path / "notes" / "a.md").read_text(encoding="utf-8") == "Draft.\n"
    assert (tmp_path / "notes" / ".voice" / "a.md.json").is_file()
    assert workspace.baseline("notes/a.md") == BASELINE
    assert workspace.read("notes/a.md") == "Draft.\n"


def test_a_document_with_no_baseline_has_none(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("Mine.\n", encoding="utf-8")
    assert FolderWorkspace(tmp_path).baseline("a.md") is None


def test_reading_a_document_that_isnt_there_is_refused(tmp_path: Path) -> None:
    with pytest.raises(WritingError, match="no file"):
        FolderWorkspace(tmp_path).read("a.md")


@pytest.mark.parametrize(
    "document", ["../outside.md", "/etc/hosts", "notes/../../x.md", "", ".", "notes/.."]
)
def test_a_document_outside_the_workspace_is_refused(tmp_path: Path, document: str) -> None:
    with pytest.raises(WritingError, match="outside"):
        FolderWorkspace(tmp_path / "work").exists(document)


def test_a_damaged_baseline_is_refused_naming_its_file(tmp_path: Path) -> None:
    (tmp_path / ".voice").mkdir()
    (tmp_path / ".voice" / "a.md.json").write_text("not json", encoding="utf-8")
    with pytest.raises(BaselineFormatError, match=r"a\.md\.json"):
        FolderWorkspace(tmp_path).baseline("a.md")


def test_a_document_that_isnt_utf8_is_refused_naming_it(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_bytes(b"caf\xe9\n")
    with pytest.raises(WritingError, match=r"a\.md.*UTF-8"):
        FolderWorkspace(tmp_path).read("a.md")


def test_keeping_over_a_baseline_needs_replace(tmp_path: Path) -> None:
    workspace = FolderWorkspace(tmp_path)
    workspace.keep("a.md", BASELINE, expected=None)
    with pytest.raises(WritingError, match="baseline"):
        workspace.keep("a.md", BASELINE, expected="Draft.\n")
    workspace.keep("a.md", BASELINE, expected="Draft.\n", replace=True)


def test_rewriting_keeps_the_files_mode_and_leaves_no_temporary_file(tmp_path: Path) -> None:
    document = tmp_path / "a.md"
    document.write_text("Mine.\n", encoding="utf-8")
    document.chmod(0o640)
    workspace = FolderWorkspace(tmp_path)
    rewrite_in_place(
        "a.md", voice=VOICE, model=FakeModel(answers=["Theirs."]), workspace=workspace, now=WHEN
    )
    assert document.read_text(encoding="utf-8") == "Theirs.\n"
    assert stat.S_IMODE(document.stat().st_mode) == 0o640
    assert sorted(path.name for path in tmp_path.rglob("*")) == [".voice", "a.md", "a.md.json"]


def test_a_draft_end_to_end_with_a_fake_model(tmp_path: Path) -> None:
    workspace = FolderWorkspace(tmp_path)
    written = draft_into(
        "update.md",
        "a status update",
        voice=VOICE,
        model=FakeModel(answers=["It starts Monday."]),
        workspace=workspace,
        now=WHEN,
    )
    assert (tmp_path / "update.md").read_text(encoding="utf-8") == "It starts Monday.\n"
    assert FolderWorkspace(tmp_path).baseline("update.md") == written.baseline


def test_a_rewrite_keeps_the_persons_original_on_disk(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("The rollout lands Monday.\n", encoding="utf-8")
    workspace = FolderWorkspace(tmp_path)
    rewrite_in_place(
        "a.md",
        voice=VOICE,
        model=FakeModel(answers=["The rollout starts Monday."]),
        workspace=workspace,
        now=WHEN,
    )
    baseline = FolderWorkspace(tmp_path).baseline("a.md")
    assert baseline is not None
    assert baseline.source == "The rollout lands Monday.\n"


def test_a_baseline_that_isnt_utf8_is_refused_naming_its_file(tmp_path: Path) -> None:
    (tmp_path / ".voice").mkdir()
    (tmp_path / ".voice" / "a.md.json").write_bytes(b"\xff")
    with pytest.raises(BaselineFormatError, match=r"a\.md\.json: not valid UTF-8"):
        FolderWorkspace(tmp_path).baseline("a.md")


def test_a_write_that_fails_leaves_the_document_and_no_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "a.md").write_text("Mine.\n", encoding="utf-8")
    original_replace = Path.replace

    def fail_on_temporary(self: Path, target: Path) -> Path:
        if self.name.endswith(".tmp"):
            raise OSError("disk full")
        return original_replace(self, target)

    monkeypatch.setattr(Path, "replace", fail_on_temporary)
    with pytest.raises(OSError, match="disk full"):
        FolderWorkspace(tmp_path).keep("a.md", BASELINE, expected="Mine.\n", replace=True)
    assert (tmp_path / "a.md").read_text(encoding="utf-8") == "Mine.\n"
    assert not list(tmp_path.glob(".*.tmp"))


def test_a_new_file_that_fails_to_write_leaves_nothing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(_source: str, _target: str) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "link", full)
    workspace = FolderWorkspace(tmp_path)
    with pytest.raises(OSError, match="disk full"):
        workspace.keep("a.md", BASELINE, expected=None)
    assert not (tmp_path / "a.md").exists()
    assert not list(tmp_path.rglob("*.tmp"))
    monkeypatch.undo()
    workspace.keep("a.md", BASELINE, expected=None)
    assert (tmp_path / "a.md").read_text(encoding="utf-8") == "Draft.\n"


def test_a_new_file_gets_the_usual_permissions(tmp_path: Path) -> None:
    FolderWorkspace(tmp_path).keep("a.md", BASELINE, expected=None)
    mask = os.umask(0)
    os.umask(mask)
    assert stat.S_IMODE((tmp_path / "a.md").stat().st_mode) == 0o666 & ~mask


def test_an_edit_saved_while_the_model_answers_wins(tmp_path: Path) -> None:
    document = tmp_path / "a.md"
    document.write_text("Mine.\n", encoding="utf-8")

    def answer_while_the_person_saves(_system: str, _prompt: str) -> str:
        document.write_text("Mine, edited.\n", encoding="utf-8")
        return "Theirs."

    with pytest.raises(WritingError, match="changed while"):
        rewrite_in_place(
            "a.md",
            voice=VOICE,
            model=FakeModel(answers=answer_while_the_person_saves),
            workspace=FolderWorkspace(tmp_path),
            now=WHEN,
        )
    assert document.read_text(encoding="utf-8") == "Mine, edited.\n"
    assert not (tmp_path / ".voice").exists()


def test_a_read_only_document_is_left_alone(tmp_path: Path) -> None:
    document = tmp_path / "a.md"
    document.write_text("Mine.\n", encoding="utf-8")
    document.chmod(0o444)
    model = FakeModel()
    try:
        with pytest.raises(WritingError, match="read-only"):
            rewrite_in_place(
                "a.md", voice=VOICE, model=model, workspace=FolderWorkspace(tmp_path), now=WHEN
            )
        assert model.calls == []
    finally:
        document.chmod(0o644)


def test_a_symlink_out_of_the_workspace_is_refused(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    (work / "shared").symlink_to(outside)
    model = FakeModel()
    with pytest.raises(WritingError, match="outside"):
        draft_into(
            "shared/x.md", "x", voice=VOICE, model=model, workspace=FolderWorkspace(work), now=WHEN
        )
    assert model.calls == []
    assert not list(outside.iterdir())


@pytest.mark.parametrize("document", [".voice/a.md.json", "notes/.voice/x", ".voice"])
def test_the_baselines_folder_isnt_a_document(tmp_path: Path, document: str) -> None:
    with pytest.raises(WritingError, match=r"\.voice"):
        FolderWorkspace(tmp_path).check(document)


def test_a_folder_isnt_a_document(tmp_path: Path) -> None:
    (tmp_path / "notes").mkdir()
    model = FakeModel()
    with pytest.raises(WritingError, match="not a file"):
        draft_into(
            "notes",
            "x",
            voice=VOICE,
            model=model,
            workspace=FolderWorkspace(tmp_path),
            now=WHEN,
            replace=True,
        )
    assert model.calls == []


def test_a_document_that_cant_be_read_is_refused_naming_it(tmp_path: Path) -> None:
    document = tmp_path / "a.md"
    document.write_text("Mine.\n", encoding="utf-8")
    document.chmod(0o000)
    try:
        with pytest.raises(WritingError, match=r"a\.md: can't be read"):
            FolderWorkspace(tmp_path).read("a.md")
    finally:
        document.chmod(0o644)


def test_a_baseline_that_cant_be_read_is_refused_naming_it(tmp_path: Path) -> None:
    workspace = FolderWorkspace(tmp_path)
    workspace.keep("a.md", BASELINE, expected=None)
    baseline = tmp_path / ".voice" / "a.md.json"
    baseline.chmod(0o000)
    try:
        with pytest.raises(BaselineFormatError, match=r"a\.md\.json: can't be read"):
            workspace.baseline("a.md")
    finally:
        baseline.chmod(0o644)


def test_a_baselines_folder_that_leads_out_of_the_workspace_is_refused(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    (work / ".voice").symlink_to(outside)
    with pytest.raises(WritingError, match="baseline leads outside"):
        FolderWorkspace(work).check("a.md")
