"""A voice on disk: a folder of its documents, its settings and its pairs."""

import stat
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from voice_learner.adapters.graduation_file import JsonlGraduationLog
from voice_learner.adapters.judgment_file import JsonlJudgmentLog
from voice_learner.adapters.pair_file import JsonlPairLog
from voice_learner.adapters.preference_file import JsonlPreferenceLog
from voice_learner.adapters.question_file import JsonlQuestionLog
from voice_learner.adapters.voice_folder import VoiceFolder
from voice_learner.core.documents import ReadOnlyError, RuleData, VoiceFormatError, parse_rules
from voice_learner.core.evidence import Sample
from voice_learner.core.graduation import Graduation, Outcome
from voice_learner.core.judging import Judgment
from voice_learner.core.pairs import Channel, Pair
from voice_learner.core.preferences import Inference, Showing
from voice_learner.core.questions import Question
from voice_learner.core.voice import Settings, parse_settings
from voice_learner.ports.voices import VoiceStore

RULES = "# Writing Style\n\n## Fewer Words\n\nSay the thing.\r\n\n## Banned Words\n\nA list.\n"


def make_voice(root: Path, **files: str) -> Path:
    folder = root / "default"
    folder.mkdir()
    for name, text in files.items():
        (folder / name).write_bytes(text.encode())
    return folder


# Settings.


def test_settings_have_defaults() -> None:
    assert parse_settings("", default_name="default") == Settings(name="default", graduate_after=3)


def test_settings_are_read() -> None:
    text = 'name = "Board"\n\n[learning]\ngraduate_after = 2\n'
    assert parse_settings(text, default_name="x") == Settings(name="Board", graduate_after=2)


def test_the_model_and_its_effort_are_read() -> None:
    text = '[model]\nname = "claude-sonnet-5-5"\neffort = "high"\n'
    settings = parse_settings(text, default_name="x")
    assert (settings.model, settings.effort) == ("claude-sonnet-5-5", "high")


def test_the_cut_pass_is_on_unless_a_voice_switches_it_off() -> None:
    assert parse_settings("", default_name="x").cut_pass is True
    off = parse_settings("[writing]\ncut_pass = false\n", default_name="x")
    assert off.cut_pass is False


def test_a_recount_judges_twenty_items_unless_a_voice_says_otherwise() -> None:
    assert parse_settings("", default_name="x").judgments == 20
    assert parse_settings("[learning]\njudgments = 0\n", default_name="x").judgments == 0


def test_graduation_is_manual_with_four_replays_unless_a_voice_says_otherwise() -> None:
    default = parse_settings("", default_name="x")
    assert (default.graduation, default.replays) == ("manual", 4)
    text = '[learning]\ngraduation = "automatic"\nreplays = 0\n'
    chosen = parse_settings(text, default_name="x")
    assert (chosen.graduation, chosen.replays) == ("automatic", 0)


def test_reasons_are_read_unless_a_voice_switches_reading_off() -> None:
    assert parse_settings("", default_name="x").read_reasons is True
    off = parse_settings("[learning]\nread_reasons = false\n", default_name="x")
    assert off.read_reasons is False


@pytest.mark.parametrize("switch", ["ask_broken_rules", "count_bans", "count_swaps"])
def test_each_learning_mechanism_is_on_unless_a_voice_switches_it_off(switch: str) -> None:
    assert getattr(parse_settings("", default_name="x"), switch) is True
    off = parse_settings(f"[learning]\n{switch} = false\n", default_name="x")
    assert getattr(off, switch) is False


def test_a_voice_that_names_no_model_leaves_it_to_the_adapter() -> None:
    settings = parse_settings("", default_name="x")
    assert (settings.model, settings.effort) == (None, None)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("name = ", "TOML"),
        ("colour = 'red'", "colour"),
        ("[learning]\nspeed = 2", "speed"),
        ("name = 3", "name"),
        ("name = ''", "name"),
        ("[learning]\ngraduate_after = 0", "graduate_after"),
        ("[learning]\ngraduate_after = true", "graduate_after"),
        ("learning = 2", "learning"),
        ("model = 'claude'", "model"),
        ("[model]\nname = 3", "name"),
        ("[model]\nname = ''", "name"),
        ("[model]\neffort = ''", "effort"),
        ("[model]\neffort = 3", "effort"),
        ("[model]\nname = ' claude-opus-5-5'", "name"),
        ("[model]\nname = 'claude-opus-5-5 '", "name"),
        ("[writing]\ncut_pass = 'yes'", "cut_pass"),
        ("[learning]\nread_reasons = 1", "read_reasons"),
        ("[learning]\nask_broken_rules = 'no'", "ask_broken_rules"),
        ("[learning]\ncount_bans = 0", "count_bans"),
        ("[writing]\ncount_swaps = false", "count_swaps"),
        ("[learning]\ngraduation = 'sometimes'", "graduation"),
        ("[learning]\nreplays = -1", "replays"),
        ("[learning]\nreplays = true", "replays"),
        ("[learning]\njudgments = -1", "judgments"),
        ("[learning]\njudgments = 2.5", "judgments"),
        ("[learning]\ninferences = -1", "inferences"),
        ("[learning]\ninferences = true", "inferences"),
        ("[writing]\nlength = 3", "length"),
        ("[model]\ntemperature = 0.2", "temperature"),
    ],
)
def test_bad_settings_are_refused(text: str, message: str) -> None:
    with pytest.raises(VoiceFormatError, match=message):
        parse_settings(text, default_name="default")


# Loading.


def test_it_is_a_voice_store(tmp_path: Path) -> None:
    store: VoiceStore = VoiceFolder(make_voice(tmp_path))
    assert store.load().rules.sections == ()


def test_an_empty_folder_is_a_voice_with_nothing_learned(tmp_path: Path) -> None:
    voice = VoiceFolder(make_voice(tmp_path)).load()
    assert voice.settings == Settings(name="default", graduate_after=3)
    assert voice.rules.render() == ""
    assert voice.essence.render() == ""
    assert voice.examples == ""


def test_a_missing_folder_is_refused(tmp_path: Path) -> None:
    with pytest.raises(VoiceFormatError, match="no voice folder"):
        VoiceFolder(tmp_path / "missing").load()


def test_a_voice_loads_every_file(tmp_path: Path) -> None:
    folder = make_voice(
        tmp_path,
        **{
            "voice.toml": 'name = "Mine"\n',
            "WritingStyle.md": RULES,
            "Essence.md": "## Plain\n\nBlunt.\n",
            "EditPatterns.md": "# Pairs\n",
        },
    )
    voice = VoiceFolder(folder).load()
    assert voice.settings.name == "Mine"
    assert [section.title for section in voice.rules.sections] == ["Fewer Words", "Banned Words"]
    assert [section.title for section in voice.essence.sections] == ["Plain"]
    assert voice.examples == "# Pairs\n"


def test_an_error_names_the_file(tmp_path: Path) -> None:
    folder = make_voice(tmp_path, **{"WritingStyle.md": "## Same\n\n## Same\n"})
    with pytest.raises(VoiceFormatError, match=r"WritingStyle\.md"):
        VoiceFolder(folder).load()


def test_a_file_that_isnt_utf8_is_refused_by_name(tmp_path: Path) -> None:
    folder = make_voice(tmp_path)
    (folder / "Essence.md").write_bytes(b"## Caf\xe9\n")
    with pytest.raises(VoiceFormatError, match=r"Essence\.md.*UTF-8"):
        VoiceFolder(folder).load()


def test_the_pairs_are_the_folders_pairs_jsonl(tmp_path: Path) -> None:
    folder = make_voice(tmp_path)
    store = VoiceFolder(folder)
    pair = Pair(
        before="a",
        after="b",
        channel=Channel.FILE_EDIT,
        recorded_at=datetime(2026, 12, 5, tzinfo=UTC),
    )
    store.pairs.append([pair])
    assert JsonlPairLog(folder / "pairs.jsonl").read() == [pair]


def test_samples_are_the_markdown_and_text_files_in_the_samples_folder(tmp_path: Path) -> None:
    folder = make_voice(tmp_path)
    assert VoiceFolder(folder).samples() == []
    samples = folder / "samples"
    samples.mkdir()
    (samples / "b.md").write_text("Second.\n", encoding="utf-8")
    (samples / "a.txt").write_text("First.\n", encoding="utf-8")
    (samples / "C.MARKDOWN").write_bytes(b"\xef\xbb\xbfThird.\n")
    (samples / "D.TXT").write_text("Fourth.\n", encoding="utf-8")
    (samples / ".hidden.md").write_text("Hidden.\n", encoding="utf-8")
    (samples / "image.png").write_bytes(b"\x89PNG")
    (samples / "folder.md").mkdir()
    assert VoiceFolder(folder).samples() == [
        Sample("C.MARKDOWN", "Third.\n"),
        Sample("D.TXT", "Fourth.\n"),
        Sample("a.txt", "First.\n"),
        Sample("b.md", "Second.\n"),
    ]


def test_a_sample_that_isnt_utf8_or_a_samples_file_is_refused_by_name(tmp_path: Path) -> None:
    folder = make_voice(tmp_path)
    (folder / "samples").write_text("not a folder", encoding="utf-8")
    with pytest.raises(VoiceFormatError, match="samples"):
        VoiceFolder(folder).samples()
    (folder / "samples").unlink()
    (folder / "samples").mkdir()
    (folder / "samples" / "old.md").write_bytes(b"Caf\xe9\n")
    with pytest.raises(VoiceFormatError, match=r"samples/old\.md.*UTF-8"):
        VoiceFolder(folder).samples()


def test_the_graduations_are_the_folders_graduations_jsonl(tmp_path: Path) -> None:
    folder = make_voice(tmp_path)
    graduate = Graduation(
        Outcome.VETOED, "utilize", ("use",), None, 3, datetime(2026, 12, 9, tzinfo=UTC)
    )
    VoiceFolder(folder).graduations.append([graduate])
    assert JsonlGraduationLog(folder / "graduations.jsonl").read() == [graduate]


def test_the_judgments_are_the_folders_judgments_jsonl(tmp_path: Path) -> None:
    folder = make_voice(tmp_path)
    judgment = Judgment(
        "a" * 16, "Say the Thing", "b" * 16, True, datetime(2026, 12, 12, tzinfo=UTC)
    )
    VoiceFolder(folder).judgments.append([judgment])
    assert JsonlJudgmentLog(folder / "judgments.jsonl").read() == [judgment]


def test_the_questions_are_the_folders_questions_jsonl(tmp_path: Path) -> None:
    folder = make_voice(tmp_path)
    question = Question("Why?", ("a" * 16,), datetime(2026, 12, 7, tzinfo=UTC))
    VoiceFolder(folder).questions.append([question])
    assert JsonlQuestionLog(folder / "questions.jsonl").read() == [question]


# Saving.


def test_saving_changes_only_the_rules_block_and_keeps_every_other_byte(tmp_path: Path) -> None:
    folder = make_voice(tmp_path, **{"WritingStyle.md": RULES})
    store = VoiceFolder(folder)
    rules = store.load().rules
    store.save_rules(rules.with_data("Banned Words", RuleData(pinned=True)))
    saved = (folder / "WritingStyle.md").read_bytes().decode()
    assert saved == RULES + "\n```voice\npinned = true\n```\n"
    assert "Say the thing.\r\n" in saved


def test_saving_an_unchanged_document_doesnt_touch_the_file(tmp_path: Path) -> None:
    folder = make_voice(tmp_path, **{"WritingStyle.md": RULES})
    store = VoiceFolder(folder)
    before = (folder / "WritingStyle.md").stat().st_mtime_ns
    store.save_rules(store.load().rules)
    assert (folder / "WritingStyle.md").stat().st_mtime_ns == before


def test_saving_over_an_edit_made_since_loading_is_refused(tmp_path: Path) -> None:
    folder = make_voice(tmp_path, **{"WritingStyle.md": RULES})
    store = VoiceFolder(folder)
    rules = store.load().rules
    (folder / "WritingStyle.md").write_text(RULES + "\n## A Rule Added by Hand\n", encoding="utf-8")
    with pytest.raises(VoiceFormatError, match="changed since"):
        store.save_rules(rules.with_data("Fewer Words", RuleData(pinned=True)))
    assert "Added by Hand" in (folder / "WritingStyle.md").read_text(encoding="utf-8")


def test_the_essence_saves_the_same_way(tmp_path: Path) -> None:
    folder = make_voice(tmp_path)
    store = VoiceFolder(folder)
    essence = store.load().essence
    store.save_essence(essence)
    assert not (folder / "Essence.md").exists()


# What the system wrote.


def test_a_voice_the_system_never_saved_has_no_copy_of_what_it_wrote(tmp_path: Path) -> None:
    store = VoiceFolder(make_voice(tmp_path, **{"WritingStyle.md": RULES}))
    assert (store.written_rules(), store.written_essence()) == (None, None)


def test_saving_keeps_a_copy_of_what_it_wrote_in_a_hidden_folder(tmp_path: Path) -> None:
    folder = make_voice(tmp_path, **{"WritingStyle.md": RULES})
    store = VoiceFolder(folder)
    saved = store.save_rules(store.load().rules.with_data("Banned Words", RuleData(pinned=True)))
    assert store.written_rules() == saved.source
    assert (folder / ".written" / "WritingStyle.md").read_bytes().decode() == saved.source
    assert store.load().rules.source == saved.source


def test_a_save_that_changed_nothing_still_keeps_its_copy(tmp_path: Path) -> None:
    store = VoiceFolder(make_voice(tmp_path, **{"WritingStyle.md": RULES}))
    store.save_rules(store.load().rules)
    assert store.written_rules() == RULES


def test_the_essence_keeps_its_copy_the_same_way_and_no_file_is_made(tmp_path: Path) -> None:
    folder = make_voice(tmp_path)
    store = VoiceFolder(folder)
    store.save_essence(store.load().essence)
    assert store.written_essence() == ""
    assert not (folder / "Essence.md").exists()


def test_a_save_refused_keeps_no_copy(tmp_path: Path) -> None:
    folder = make_voice(tmp_path, **{"WritingStyle.md": RULES})
    store = VoiceFolder(folder)
    rules = store.load().rules
    (folder / "WritingStyle.md").write_text(RULES + "\n## Added by Hand\n", encoding="utf-8")
    with pytest.raises(VoiceFormatError):
        store.save_rules(rules)
    assert store.written_rules() is None


def test_a_copy_that_cant_be_kept_fails_the_save_and_leaves_no_temporary_file(
    tmp_path: Path,
) -> None:
    folder = make_voice(tmp_path, **{"WritingStyle.md": RULES})
    (folder / ".written" / "WritingStyle.md").mkdir(parents=True)
    store = VoiceFolder(folder)
    with pytest.raises(IsADirectoryError):
        store.save_rules(store.load().rules)
    assert [path.name for path in (folder / ".written").iterdir()] == ["WritingStyle.md"]


def test_a_copy_that_isnt_text_is_a_format_error_naming_it(tmp_path: Path) -> None:
    folder = make_voice(tmp_path)
    (folder / ".written").mkdir()
    (folder / ".written" / "WritingStyle.md").write_bytes(b"\xff")
    with pytest.raises(VoiceFormatError, match=r"\.written/WritingStyle\.md"):
        VoiceFolder(folder).written_rules()


def test_saving_returns_the_document_as_saved_and_saves_chain(tmp_path: Path) -> None:
    folder = make_voice(tmp_path, **{"WritingStyle.md": RULES})
    store = VoiceFolder(folder)
    saved = store.save_rules(store.load().rules.with_data("Fewer Words", RuleData(pinned=True)))
    assert saved.source == (folder / "WritingStyle.md").read_bytes().decode()
    store.save_rules(saved.with_data("Banned Words", RuleData(pinned=True)))
    rules = store.load().rules
    assert rules.section("Fewer Words").data == RuleData(pinned=True)
    assert rules.section("Banned Words").data == RuleData(pinned=True)


def test_saving_writes_through_a_symlink_and_keeps_the_files_mode(tmp_path: Path) -> None:
    folder = make_voice(tmp_path)
    real = tmp_path / "real.md"
    real.write_text(RULES, encoding="utf-8")
    real.chmod(0o640)
    (folder / "WritingStyle.md").symlink_to(real)
    store = VoiceFolder(folder)
    store.save_rules(store.load().rules.with_data("Fewer Words", RuleData(pinned=True)))
    assert (folder / "WritingStyle.md").is_symlink()
    assert "pinned = true" in real.read_text(encoding="utf-8")
    assert stat.S_IMODE(real.stat().st_mode) == 0o640
    assert not list(tmp_path.glob("**/.*tmp*"))


def test_rules_that_can_be_written_or_made_pass_the_check(tmp_path: Path) -> None:
    VoiceFolder(tmp_path).check_rules()
    (tmp_path / "WritingStyle.md").write_text("## One\n", encoding="utf-8")
    VoiceFolder(tmp_path).check_rules()


def test_a_read_only_file_is_left_alone(tmp_path: Path) -> None:
    folder = make_voice(tmp_path, **{"WritingStyle.md": RULES})
    (folder / "WritingStyle.md").chmod(0o444)
    store = VoiceFolder(folder)
    try:
        with pytest.raises(ReadOnlyError, match="read-only"):
            VoiceFolder(folder).check_rules()
        with pytest.raises(ReadOnlyError, match="read-only"):
            store.save_rules(store.load().rules.with_data("Fewer Words", RuleData(pinned=True)))
        assert (folder / "WritingStyle.md").read_bytes().decode() == RULES
    finally:
        (folder / "WritingStyle.md").chmod(0o644)


def test_a_folder_given_as_dot_is_named_for_where_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = make_voice(tmp_path)
    monkeypatch.chdir(folder)
    assert VoiceFolder(Path()).load().settings.name == "default"


def test_a_folder_in_a_files_place_is_refused_by_name(tmp_path: Path) -> None:
    folder = make_voice(tmp_path)
    (folder / "Essence.md").mkdir()
    with pytest.raises(VoiceFormatError, match=r"Essence\.md"):
        VoiceFolder(folder).load()


def test_a_file_that_cant_be_read_is_refused_by_name(tmp_path: Path) -> None:
    folder = make_voice(tmp_path, **{"WritingStyle.md": RULES})
    (folder / "WritingStyle.md").chmod(0o000)
    try:
        with pytest.raises(VoiceFormatError, match=r"WritingStyle\.md: can't be read"):
            VoiceFolder(folder).load()
    finally:
        (folder / "WritingStyle.md").chmod(0o644)


def test_a_document_for_a_file_that_doesnt_exist_yet_creates_it(tmp_path: Path) -> None:
    folder = make_voice(tmp_path)
    new = replace(parse_rules("## A\n\nSay it.\n"), source="")
    saved = VoiceFolder(folder).save_rules(new)
    assert (folder / "WritingStyle.md").read_text(encoding="utf-8") == "## A\n\nSay it.\n"
    assert saved.source == "## A\n\nSay it.\n"


def test_an_edit_in_the_last_moment_before_saving_wins_and_leaves_no_file_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = make_voice(tmp_path, **{"WritingStyle.md": RULES})
    store = VoiceFolder(folder)
    rules = store.load().rules.with_data("Fewer Words", RuleData(pinned=True))
    checks = 0
    original = VoiceFolder._check_unchanged

    def edit_before_the_second_check(self: VoiceFolder, name: str, source: str) -> None:
        nonlocal checks
        checks += 1
        if checks == 2:
            (folder / name).write_text(RULES + "\n## Added by Hand\n", encoding="utf-8")
        original(self, name, source)

    monkeypatch.setattr(VoiceFolder, "_check_unchanged", edit_before_the_second_check)
    with pytest.raises(VoiceFormatError, match="changed since"):
        store.save_rules(rules)
    assert "Added by Hand" in (folder / "WritingStyle.md").read_text(encoding="utf-8")
    assert [path.name for path in folder.iterdir()] == ["WritingStyle.md"]


def test_the_preferences_are_the_folders_preferences_jsonl(tmp_path: Path) -> None:
    folder = make_voice(tmp_path)
    inference = Inference(
        ("a" * 16,),
        (Showing("Lead With the Point", "Put it first.", ("a" * 16,)),),
        datetime(2026, 12, 20, tzinfo=UTC),
    )
    VoiceFolder(folder).preferences.append([inference])
    assert JsonlPreferenceLog(folder / "preferences.jsonl").read() == [inference]


def test_a_recount_reads_five_calls_of_edits_unless_a_voice_says_otherwise() -> None:
    assert parse_settings("", default_name="x").inferences == 5
    assert parse_settings("[learning]\ninferences = 0\n", default_name="x").inferences == 0
