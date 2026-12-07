"""Learning: a person's edits recorded as pairs, from a drafted file or from two texts."""

import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pytest

from fakes import FakeModel, FakeWorkspace
from voice_learner.adapters.pair_file import JsonlPairLog
from voice_learner.adapters.workspace_folder import FolderWorkspace
from voice_learner.core.baselines import Baseline, Kind
from voice_learner.core.documents import parse_essence, parse_rules
from voice_learner.core.learning import LearningError, learn_from_file, learn_from_texts
from voice_learner.core.pairs import Channel, Pair, Reason
from voice_learner.core.voice import Settings, Voice
from voice_learner.core.writing import draft_into

WHEN = datetime(2026, 12, 7, 9, 30, tzinfo=UTC)
LATER = datetime(2026, 12, 8, 9, 30, tzinfo=UTC)
DRAFT = "## Status\n\nThe team will genuinely ship it in March.\n\nIt reports weekly.\n"


@dataclass
class Log:
    """A `PairLog` in memory."""

    pairs: list[Pair] = field(default_factory=list)

    def append(self, pairs: object) -> int:
        """Add the pairs not kept already."""
        known = {pair.id for pair in self.pairs}
        new = [pair for pair in pairs if pair.id not in known]  # type: ignore[attr-defined]
        self.pairs += new
        return len(new)

    def read(self) -> list[Pair]:
        """Every pair kept."""
        return list(self.pairs)


def drafted(text: str = DRAFT) -> FakeWorkspace:
    baseline = Baseline(Kind.DRAFT, "mine", "claude-x", WHEN, "a status", DRAFT)
    return FakeWorkspace(files={"a.md": text}, baselines={"a.md": baseline})


def test_each_changed_paragraph_of_a_drafted_file_is_a_pair_with_where_it_came_from() -> None:
    edited = DRAFT.replace("will genuinely ship", "ships").replace("It reports weekly.\n", "")
    log = Log()
    learned = learn_from_file("a.md", workspace=drafted(edited), log=log, now=LATER)
    assert [(pair.before, pair.after) for pair in log.pairs] == [
        ("The team will genuinely ship it in March.", "The team ships it in March."),
        ("It reports weekly.", ""),
    ]
    pair = log.pairs[0]
    assert (pair.channel, pair.recorded_at) == (Channel.FILE_EDIT, LATER)
    assert pair.context == {
        "document": "a.md",
        "kind": "draft",
        "voice": "mine",
        "model": "claude-x",
        "before_by": "model",
    }
    assert (len(learned.pairs), learned.added) == (2, 2)


def test_a_reason_goes_with_every_pair_of_the_learn() -> None:
    edited = DRAFT.replace("will genuinely ship", "ships").replace("weekly", "each week")
    log = Log()
    reason = Reason(text="cut the filler", tags=frozenset({"length"}))
    learn_from_file("a.md", workspace=drafted(edited), log=log, now=LATER, reason=reason)
    assert {pair.reason for pair in log.pairs} == {reason}


def test_the_baseline_moves_on_and_the_next_learn_records_only_what_changed_since() -> None:
    workspace = drafted(DRAFT.replace("will genuinely ship", "ships"))
    log = Log()
    learn_from_file("a.md", workspace=workspace, log=log, now=LATER)
    baseline = workspace.baselines["a.md"]
    assert baseline.text == workspace.files["a.md"]
    assert (baseline.kind, baseline.model, baseline.created_at) == (Kind.DRAFT, "claude-x", WHEN)
    workspace.files["a.md"] = workspace.files["a.md"].replace("weekly", "each week")
    learn_from_file("a.md", workspace=workspace, log=log, now=LATER)
    assert [(pair.before, pair.after) for pair in log.pairs][1:] == [
        ("It reports weekly.", "It reports each week.")
    ]


def test_a_file_unchanged_since_its_baseline_records_nothing_and_writes_nothing() -> None:
    workspace = drafted()
    log = Log()
    learned = learn_from_file("a.md", workspace=workspace, log=log, now=LATER)
    assert (learned.pairs, learned.added, log.pairs) == ((), 0, [])
    assert workspace.baselines["a.md"].text == DRAFT


def test_a_file_the_tool_never_wrote_has_nothing_to_learn_from() -> None:
    with pytest.raises(LearningError, match="no baseline"):
        learn_from_file("a.md", workspace=FakeWorkspace(files={"a.md": "x"}), log=Log(), now=WHEN)


def test_a_file_that_cant_be_read_or_written_is_a_learning_error() -> None:
    workspace = drafted(DRAFT.replace("weekly", "each week"))
    workspace.read_only.add("a.md")
    with pytest.raises(LearningError, match="read-only"):
        learn_from_file("a.md", workspace=workspace, log=Log(), now=LATER)


def test_a_learn_needs_a_time_with_a_zone() -> None:
    with pytest.raises(LearningError, match="time zone"):
        learn_from_file("a.md", workspace=drafted(), log=Log(), now=datetime(2026, 12, 7))


def test_two_texts_give_before_and_after_pairs_with_their_context() -> None:
    log = Log()
    learned = learn_from_texts(
        "We will genuinely ship.\n",
        "We ship.\n",
        log=log,
        now=WHEN,
        context={"before": "a.md", "after": "b.md"},
    )
    assert [(pair.before, pair.after, pair.channel) for pair in log.pairs] == [
        ("We will genuinely ship.", "We ship.", Channel.BEFORE_AFTER)
    ]
    assert log.pairs[0].context == {"before": "a.md", "after": "b.md"}
    assert learned.added == 1
    assert learn_from_texts("Same.\n", "Same.\n", log=log, now=WHEN).pairs == ()


def test_a_draft_edited_on_disk_is_learned_into_the_voices_pair_file(tmp_path: Path) -> None:
    voice = Voice(Settings(name="mine", cut_pass=False), parse_rules(""), parse_essence(""), "")
    workspace = FolderWorkspace(tmp_path / "work")
    draft_into(
        "notes/update.md",
        "a status",
        voice=voice,
        model=FakeModel(answers=["The rollout will genuinely finish in March."]),
        workspace=workspace,
        now=WHEN,
    )
    document = tmp_path / "work" / "notes" / "update.md"
    document.write_text("The rollout finishes in March.\n", encoding="utf-8")
    log = JsonlPairLog(tmp_path / "voice" / "pairs.jsonl")
    learn_from_file("notes/update.md", workspace=workspace, log=log, now=LATER)
    assert [(pair.before, pair.after) for pair in log.read()] == [
        ("The rollout will genuinely finish in March.", "The rollout finishes in March.")
    ]
    baseline = workspace.baseline("notes/update.md")
    assert baseline is not None
    assert baseline.text == "The rollout finishes in March.\n"
    assert document.read_text(encoding="utf-8") == "The rollout finishes in March.\n"


def test_a_file_saved_during_the_learn_keeps_the_text_learned_as_its_baseline() -> None:
    class Busy(FakeWorkspace):
        def read(self, document: str) -> str:
            """Read the document, then save another edit to it, as the person might."""
            text = super().read(document)
            self.files[document] = text + "\nAnother edit.\n"
            return text

    edited = DRAFT.replace("weekly", "each week")
    workspace = Busy(files={"a.md": edited}, baselines=drafted().baselines)
    log = Log()
    learn_from_file("a.md", workspace=workspace, log=log, now=LATER)
    assert workspace.baselines["a.md"].text == edited
    learn_from_file(
        "a.md",
        workspace=FakeWorkspace(files=workspace.files, baselines=workspace.baselines),
        log=log,
        now=LATER,
    )
    assert [(pair.before, pair.after) for pair in log.pairs] == [
        ("It reports weekly.", "It reports each week."),
        ("", "Another edit."),
    ]


def test_a_learn_leaves_the_document_itself_alone(tmp_path: Path) -> None:
    voice = Voice(Settings(name="mine", cut_pass=False), parse_rules(""), parse_essence(""), "")
    workspace = FolderWorkspace(tmp_path)
    model = FakeModel(answers=["The rollout will genuinely finish."])
    draft_into("a.md", "x", voice=voice, model=model, workspace=workspace, now=WHEN)
    document = tmp_path / "a.md"
    document.write_text("The rollout finishes.\n", encoding="utf-8")
    os.link(document, tmp_path / "linked.md")
    inode = document.stat().st_ino
    learn_from_file("a.md", workspace=workspace, log=Log(), now=LATER)
    assert (document.stat().st_ino, document.stat().st_nlink) == (inode, 2)


def test_pairs_say_whether_the_before_was_the_models_or_the_persons() -> None:
    workspace = drafted(DRAFT.replace("weekly", "each week"))
    log = Log()
    learn_from_file("a.md", workspace=workspace, log=log, now=LATER)
    assert workspace.baselines["a.md"].learned_at == LATER
    workspace.files["a.md"] = workspace.files["a.md"].replace("will genuinely ship", "ships")
    learn_from_file("a.md", workspace=workspace, log=log, now=LATER)
    assert [pair.context["before_by"] for pair in log.pairs] == ["model", "person"]


def test_a_document_is_named_the_same_however_its_path_is_spelled() -> None:
    log = Log()
    learn_from_file(
        "./notes/../a.md",
        workspace=drafted(DRAFT.replace("weekly", "each week")),
        log=log,
        now=LATER,
    )
    assert log.pairs[0].context["document"] == "a.md"


def test_a_baseline_that_cant_be_written_says_the_pairs_are_recorded() -> None:
    class Full(FakeWorkspace):
        def keep_baseline(self, document: str, baseline: Baseline) -> None:
            """Fail as a full disk would."""
            raise OSError(28, "No space left on device", f".voice/{document}.{baseline.voice}")

    workspace = Full(
        files={"a.md": DRAFT.replace("weekly", "each week")}, baselines=drafted().baselines
    )
    log = Log()
    with pytest.raises(LearningError, match=r"pairs are recorded.*No space left"):
        learn_from_file("a.md", workspace=workspace, log=log, now=LATER)
    assert len(log.pairs) == 1


def test_a_pair_log_that_cant_be_written_is_a_learning_error() -> None:
    class Broken(Log):
        def append(self, pairs: object) -> int:
            """Fail as a read-only voice folder would, after looking at what it was given."""
            raise PermissionError(13, "Permission denied", f"pairs.jsonl ({len(list(pairs))})")  # type: ignore[call-overload]

    with pytest.raises(LearningError, match="Permission denied"):
        learn_from_file(
            "a.md", workspace=drafted(DRAFT.replace("weekly", "each week")), log=Broken(), now=LATER
        )
