"""The command line that scores a writer's held-out edits against the learned voice."""

import json
import re
from pathlib import Path

import pytest

import run_past_edits
from fakes import FakeModel
from mining_repo import Repo
from test_past_edits import habit, pair
from voice_learner.adapters.pair_file import JsonlPairLog
from voice_learner.adapters.voice_folder import VoiceFolder
from voice_learner.core.documents import parse_essence
from voice_learner.core.pairs import Channel, Pair
from voice_learner.ports.model import Model

ROOT = Path(__file__).resolve().parents[1]
RULES = ROOT / "examples" / "voices" / "default"


def rewriting(_system: str, prompt: str) -> str:
    found = re.search(r"<(text|draft)>\n(.*?)\n</\1>", prompt, re.DOTALL)
    assert found is not None
    return found.group(2).replace("utilize", "use")


def make_set(folder: Path, train: list[Pair] | None = None, test: list[Pair] | None = None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    JsonlPairLog(folder / "train.jsonl").append(train if train is not None else habit())
    JsonlPairLog(folder / "test.jsonl").append(
        test if test is not None else [pair("We utilize it.", "We use it.", 9, "Plain")]
    )
    return folder


def main(args: list[str], model: Model | None = None) -> int:
    made = model or FakeModel(answers=rewriting, name="fake")
    return run_past_edits.main(args, voice_model=lambda _settings: made)


def test_a_run_builds_the_voice_scores_the_held_out_pairs_and_writes_it_all_down(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = make_set(tmp_path / "set")
    out = tmp_path / "out"
    code = main(["--rules", str(RULES), "--set", str(folder), "--out", str(out)])
    assert code == 0
    voice = VoiceFolder(out / "voice").load()
    assert (voice.settings.judgments, voice.settings.ask_broken_rules) == (0, False)
    assert voice.settings.graduate_after == VoiceFolder(RULES).load().settings.graduate_after
    assert voice.settings.name == "past-edits"
    assert "## 1. American spellings" in (out / "voice" / "WritingStyle.md").read_text()
    assert len((out / "voice" / "pairs.jsonl").read_text().splitlines()) == 3
    (trial,) = [json.loads(line) for line in (out / "trials.jsonl").read_text().splitlines()]
    assert (trial["cold"], trial["voice_cost"], trial["samples_cost"]) == (1, 0, 0)
    summary = (out / "summary.md").read_text()
    assert "## Past Edits: 1 held-out pair" in summary
    assert "| Training pairs learned | 3 |" in summary
    assert "| Graduated | utilize |" in summary
    assert "| Switched off | ask_broken_rules, judgments, inferences |" in summary
    assert "| Mean cost, cold | 1.0 |" in summary
    assert "| Mean cost, in the voice | 0.0 |" in summary
    assert "| Mean cost, after samples | 0.0 |" in summary
    assert "| Rewriter | fake |" in summary
    assert f"| Rules | {RULES} |" in summary
    said = capsys.readouterr().out
    assert "3 pairs learned" in said
    assert "1 held-out pair, 1 scored every way, 0 failed" in said


def test_an_edit_that_breaks_a_rule_asks_nothing_and_is_learned(tmp_path: Path) -> None:
    broken = pair("We ship it.", "We genuinely ship it.", 9)
    folder = make_set(tmp_path / "set", train=[*habit(), broken])
    out = tmp_path / "out"
    assert main(["--rules", str(RULES), "--set", str(folder), "--out", str(out)]) == 0
    summary = (out / "summary.md").read_text()
    assert "| Waiting on a question | 0 |" in summary
    assert not (out / "voice" / "questions.jsonl").exists()
    rules = VoiceFolder(out / "voice").load().rules
    (rule,) = [s for s in rules.sections if any("genuinely" in e.words for e in s.data.banned)]
    assert rule.data.evidence.against == 1


def test_the_voice_built_keeps_the_rules_folders_switches(tmp_path: Path) -> None:
    rules = tmp_path / "rules"
    rules.mkdir()
    (rules / "WritingStyle.md").write_text((RULES / "WritingStyle.md").read_text())
    (rules / "voice.toml").write_text(
        "[writing]\ncut_pass = false\n\n[learning]\nread_reasons = false\n"
        "ask_broken_rules = false\ncount_bans = false\ncount_swaps = false\n"
    )
    out = tmp_path / "out"
    folder = make_set(tmp_path / "set")
    assert main(["--rules", str(rules), "--set", str(folder), "--out", str(out)]) == 0
    settings = VoiceFolder(out / "voice").load().settings
    switches = (settings.cut_pass, settings.read_reasons, settings.ask_broken_rules)
    assert switches == (False, False, False)
    assert (settings.count_bans, settings.count_swaps) == (False, False)
    switched = (
        "cut_pass, read_reasons, ask_broken_rules, count_bans, count_swaps, judgments, inferences"
    )
    assert f"| Switched off | {switched} |" in (out / "summary.md").read_text()


def test_the_summary_says_what_went_wrong_in_the_reading_under_its_own_heading(
    tmp_path: Path,
) -> None:
    def refusing(system: str, prompt: str) -> str:
        return "no" if '"preferences"' in prompt else rewriting(system, prompt)

    folder, out = make_set(tmp_path / "set"), tmp_path / "out"
    args = ["--rules", str(RULES), "--set", str(folder), "--out", str(out), "--inferences", "1"]
    assert main(args, FakeModel(answers=refusing, name="fake")) == 0
    summary = (out / "summary.md").read_text()
    assert "Went wrong while the edits were read and counted:\n\n- the model couldn't" in summary
    assert "Skipped by the consolidation" not in summary


@pytest.mark.parametrize("count", ["-1", "x", "1.5"])
def test_inferences_that_arent_a_count_stop_the_run_before_it_makes_anything(
    tmp_path: Path, count: str, capsys: pytest.CaptureFixture[str]
) -> None:
    folder, out = make_set(tmp_path / "set"), tmp_path / "out"
    with pytest.raises(SystemExit):
        main(
            [
                "--rules",
                str(RULES),
                "--set",
                str(folder),
                "--out",
                str(out),
                f"--inferences={count}",
            ]
        )
    assert "0 or more" in capsys.readouterr().err
    assert not out.exists()


def test_the_summary_can_go_to_another_file_too(tmp_path: Path) -> None:
    folder = make_set(tmp_path / "set")
    summary = tmp_path / "all.md"
    summary.write_text("# Runs\n")
    main(
        [
            "--rules",
            str(RULES),
            "--set",
            str(folder),
            "--out",
            str(tmp_path / "o"),
            "--summary",
            str(summary),
        ]
    )
    assert summary.read_text().startswith("# Runs\n")
    assert "## Past Edits: 1 held-out pair" in summary.read_text()


def test_the_set_defaults_to_the_miners_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    folder = make_set(tmp_path / "ai-voice-learner" / "evals" / "past-edits")
    out = tmp_path / "ai-voice-learner" / "evals" / "past-edits" / "runs"
    assert main(["--rules", str(RULES)]) == 0
    (run,) = list(out.iterdir())
    assert (run / "trials.jsonl").exists()
    assert str(run.relative_to(folder)).startswith("runs/")


def test_a_set_that_isnt_there_stops_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        ["--rules", str(RULES), "--set", str(tmp_path / "none"), "--out", str(tmp_path / "o")]
    )
    assert code == 1
    assert "no pairs at" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


def test_a_run_wont_write_over_an_earlier_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = make_set(tmp_path / "set")
    out = tmp_path / "out"
    out.mkdir()
    assert main(["--rules", str(RULES), "--set", str(folder), "--out", str(out)]) == 1
    assert "exists" in capsys.readouterr().err


def test_a_run_wont_write_inside_a_git_repo(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = make_set(tmp_path / "set")
    Repo(tmp_path / "repo")
    code = main(
        ["--rules", str(RULES), "--set", str(folder), "--out", str(tmp_path / "repo" / "out")]
    )
    assert code == 1
    assert "inside a git repo" in capsys.readouterr().err


def test_rules_that_cant_be_read_stop_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = make_set(tmp_path / "set")
    code = main(
        ["--rules", str(tmp_path / "nowhere"), "--set", str(folder), "--out", str(tmp_path / "o")]
    )
    assert code == 1
    assert "no voice folder" in capsys.readouterr().err


def test_a_run_with_nothing_scored_exits_with_an_error(tmp_path: Path) -> None:
    folder = make_set(tmp_path / "set")
    model = FakeModel(answers=lambda _s, _p: "   ", name="blank")
    assert (
        main(["--rules", str(RULES), "--set", str(folder), "--out", str(tmp_path / "o")], model)
        == 1
    )


def test_the_essence_and_the_examples_come_along_with_the_rules(tmp_path: Path) -> None:
    rules = tmp_path / "rules"
    rules.mkdir()
    (rules / "WritingStyle.md").write_text(
        '## 1. Plain\n\n```voice\n[[banned]]\nword = "leverage"\n```\n'
    )
    (rules / "Essence.md").write_text("## Blunt\n\nSays it.\n")
    (rules / "EditPatterns.md").write_text("# Pairs\n")
    (rules / "pairs.jsonl").write_text("not copied\n")
    folder = make_set(tmp_path / "set")
    out = tmp_path / "out"
    assert main(["--rules", str(rules), "--set", str(folder), "--out", str(out)]) == 0
    essence = parse_essence((out / "voice" / "Essence.md").read_text())
    assert essence.without_blocks() == "## Blunt\n\nSays it.\n"
    assert (out / "voice" / "EditPatterns.md").read_text() == "# Pairs\n"
    assert "not copied" not in (out / "voice" / "pairs.jsonl").read_text()


def test_the_rules_it_starts_from_are_the_persons_and_pinned(tmp_path: Path) -> None:
    rules = tmp_path / "rules"
    rules.mkdir()
    (rules / "WritingStyle.md").write_text("## 1. Plain\n\nSay it plainly.\n")
    (rules / "Essence.md").write_text("## Blunt\n\nSays it.\n")
    out = tmp_path / "out"
    assert (
        main(["--rules", str(rules), "--set", str(make_set(tmp_path / "set")), "--out", str(out)])
        == 0
    )
    voice = VoiceFolder(out / "voice").load()
    assert voice.rules.section("Plain").data.pinned
    assert voice.essence.section("Blunt").data.pinned
    pairs = JsonlPairLog(out / "voice" / "pairs.jsonl").read()
    assert not [pair for pair in pairs if pair.channel is Channel.LAYER_EDIT]


def test_the_subscription_is_the_default_backend(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from voice_learner.adapters.claude_code import ClaudeCodeModel

    asked: list[object] = []

    def from_settings(settings: object, **_kwargs: object) -> Model:
        asked.append(settings)
        return FakeModel(answers=rewriting)

    monkeypatch.setattr(ClaudeCodeModel, "from_settings", from_settings)
    folder = make_set(tmp_path / "set")
    assert (
        run_past_edits.main(
            ["--rules", str(RULES), "--set", str(folder), "--out", str(tmp_path / "o")]
        )
        == 0
    )
    assert len(asked) == 1


def test_the_built_voice_consolidates_once_whatever_the_rules_say(tmp_path: Path) -> None:
    rules = tmp_path / "rules"
    rules.mkdir()
    (rules / "WritingStyle.md").write_text(
        '## 1. Plain\n\n```voice\n[[banned]]\nword = "leverage"\n```\n'
    )
    (rules / "voice.toml").write_text(
        'name = "r"\n\n[learning]\ngraduation = "automatic"\nreplays = 0\n'
    )
    folder = make_set(tmp_path / "set")
    out = tmp_path / "out"
    assert main(["--rules", str(rules), "--set", str(folder), "--out", str(out)]) == 0
    assert VoiceFolder(out / "voice").load().settings.graduation == "manual"
    summary = (out / "summary.md").read_text()
    assert "| Graduated | utilize |" in summary
    assert "| Waiting on a question | 0 |" in summary
