"""A workspace held in memory, for an eval or a server that keeps no files."""

from datetime import UTC, datetime

import pytest

from fakes import FakeModel
from voice_learner.adapters.workspace_memory import MemoryWorkspace
from voice_learner.core.baselines import Baseline, Kind
from voice_learner.core.documents import parse_essence, parse_rules
from voice_learner.core.voice import Settings, Voice
from voice_learner.core.writing import WritingError, rewrite_in_place

WHEN = datetime(2026, 12, 5, 9, 30, tzinfo=UTC)


def baseline(text: str) -> Baseline:
    return Baseline(
        kind=Kind.REWRITE, voice="v", model="m", created_at=WHEN, source="Mine.\n", text=text
    )


def test_a_kept_baseline_writes_the_document_and_stays_beside_it() -> None:
    workspace = MemoryWorkspace({"a.md": "Mine.\n"})
    assert (workspace.exists("a.md"), workspace.baseline("a.md")) == (True, None)
    workspace.keep("a.md", baseline("Theirs.\n"), expected="Mine.\n")
    assert workspace.read("a.md") == "Theirs.\n"
    assert workspace.baseline("a.md") == baseline("Theirs.\n")


def test_a_new_document_is_written_when_none_was_expected() -> None:
    workspace = MemoryWorkspace()
    assert not workspace.exists("new.md")
    workspace.keep("new.md", baseline("Text.\n"), expected=None)
    assert workspace.read("new.md") == "Text.\n"


def test_a_document_that_changed_since_it_was_read_isnt_written() -> None:
    workspace = MemoryWorkspace({"a.md": "Edited.\n"})
    with pytest.raises(WritingError, match="changed while"):
        workspace.keep("a.md", baseline("Theirs.\n"), expected="Mine.\n")
    assert workspace.read("a.md") == "Edited.\n"


def test_a_baseline_is_written_over_only_when_asked() -> None:
    workspace = MemoryWorkspace({"a.md": "Mine.\n"})
    workspace.keep("a.md", baseline("One.\n"), expected="Mine.\n")
    with pytest.raises(WritingError, match="baseline already"):
        workspace.keep("a.md", baseline("Two.\n"), expected="One.\n")
    workspace.keep("a.md", baseline("Two.\n"), expected="One.\n", replace=True)
    assert workspace.read("a.md") == "Two.\n"


def test_a_missing_document_and_a_blank_name_are_refused() -> None:
    workspace = MemoryWorkspace()
    with pytest.raises(WritingError, match="no document"):
        workspace.read("a.md")
    with pytest.raises(WritingError, match="name"):
        workspace.check(" ")


def test_the_callers_documents_are_copied() -> None:
    documents = {"a.md": "Mine.\n"}
    MemoryWorkspace(documents).keep("a.md", baseline("Theirs.\n"), expected="Mine.\n")
    assert documents == {"a.md": "Mine.\n"}


def test_a_rewrite_runs_in_memory() -> None:
    voice = Voice(Settings(name="v"), parse_rules(""), parse_essence(""), "")
    workspace = MemoryWorkspace({"a.md": "Mine.\n"})
    rewrite_in_place(
        "a.md", voice=voice, model=FakeModel(answers=["Theirs."]), workspace=workspace, now=WHEN
    )
    assert workspace.read("a.md") == "Theirs.\n"
    written = workspace.baseline("a.md")
    assert written is not None
    assert written.source == "Mine.\n"


def test_a_baseline_is_kept_alone_without_touching_the_document() -> None:
    workspace = MemoryWorkspace({"a.md": "Mine.\n"})
    workspace.keep_baseline("a.md", baseline("Mine.\n"))
    assert (workspace.read("a.md"), workspace.baseline("a.md")) == ("Mine.\n", baseline("Mine.\n"))
