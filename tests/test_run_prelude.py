"""The command line that runs PRELUDE's benchmark against an agent."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

import fake_claude
import run_prelude
from fakes import FakeModel
from voice_eval import backends
from voice_eval.backends import Backend
from voice_eval.prelude.agents import LEARNING
from voice_eval.prelude.sources import Source
from voice_learner.adapters.claude import DEFAULT_MODEL, ClaudeModel
from voice_learner.adapters.claude_code import ClaudeCodeModel
from voice_learner.adapters.voice_folder import VoiceFolder
from voice_learner.core.voice import parse_settings
from voice_learner.ports.model import Model, ModelRejectedError, ModelUnavailableError

ROOT = Path(__file__).resolve().parents[1]
ROW = {
    "article": "A story.",
    "post": "A post.",
    "abstract": "An abstract.",
    "title": "A title",
    "author_highlights": ["A highlight"],
    "text": '"' + "w " * 600 + '"',
}


def rows(_source: Source) -> Sequence[Mapping[str, Any]]:
    return [ROW] * 4


def answer(_system: str, prompt: str) -> str:
    return "No." if prompt.endswith("Please answer yes or no.") else "Some text."


class Models:
    """Every model the run asks for, by name, each a fake."""

    def __init__(self) -> None:
        self.made: dict[str, FakeModel] = {}

    def __call__(self, name: str) -> Model:
        """The fake model of that name, made the first time it's asked for."""
        self.made[name] = self.made.get(name) or FakeModel(answers=answer, name=name)
        return self.made[name]


def main(args: list[str], models: Models | None = None) -> int:
    made = models or Models()
    return run_prelude.main(
        args,
        model_for=made,
        voice_model=lambda settings: made(f"voice:{settings.name}:{settings.effort}"),
        rows=rows,
    )


def test_a_run_writes_a_record_per_message_and_says_how_it_went(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "runs" / "cold.jsonl"
    code = main(["--task", "summarization", "--count", "5", "--seed", "1", "--out", str(out)])
    assert code == 0
    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(records) == 5
    assert {record["cost"] for record in records} == {0}
    assert all(record["accepted"] is False for record in records)
    said = capsys.readouterr().out
    assert "5 messages, 0 failed, 0 accepted as written" in said
    assert "mean cost 0.0" in said


def test_the_writer_and_the_user_are_the_models_named(tmp_path: Path) -> None:
    models = Models()
    args = ["--task", "email", "--count", "4", "--out", str(tmp_path / "r.jsonl")]
    main([*args, "--model", "writer-x", "--user-model", "user-y"], models)
    assert sorted(models.made) == ["user-y", "writer-x"]
    assert all("yes or no" not in prompt for _, prompt in models.made["writer-x"].calls)


def test_the_voice_rewrites_with_its_own_settings_and_the_cold_answer_is_the_cold_runs(
    tmp_path: Path,
) -> None:
    voice = tmp_path / "voice"
    voice.mkdir()
    (voice / "voice.toml").write_text('name = "mine"\n\n[model]\neffort = "high"\n')
    (voice / "WritingStyle.md").write_text("## Short\n\nShort sentences.\n")
    models = Models()
    args = ["--task", "summarization", "--count", "5", "--out", str(tmp_path / "r.jsonl")]
    assert main([*args, "--voice", str(voice), "--user-model", "user"], models) == 0
    assert sorted(models.made) == [DEFAULT_MODEL, "user", "voice:mine:high"]
    assert all("<rules>" not in system for system, _ in models.made[DEFAULT_MODEL].calls)
    assert all("<rules>" in system for system, _ in models.made["voice:mine:high"].calls)


def test_a_count_too_small_to_sample_stops_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "r.jsonl"
    assert main(["--task", "summarization", "--count", "2", "--out", str(out)]) == 1
    assert not out.exists()
    assert "at least 5" in capsys.readouterr().err


def test_a_run_wont_write_over_an_earlier_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "r.jsonl"
    out.write_text("earlier\n")
    assert main(["--task", "email", "--count", "4", "--out", str(out)]) == 1
    assert out.read_text() == "earlier\n"
    assert "exists" in capsys.readouterr().err


def test_a_model_that_cant_be_set_up_stops_the_run_before_it_starts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def no_key(_name: str) -> Model:
        raise ModelRejectedError("no credentials")

    out = tmp_path / "r.jsonl"
    code = run_prelude.main(
        ["--task", "email", "--count", "4", "--out", str(out)],
        model_for=no_key,
        voice_model=ClaudeModel.from_settings,
        rows=rows,
    )
    assert code == 1
    assert not out.exists()
    assert "no credentials" in capsys.readouterr().err


def test_the_api_backend_is_claude_with_its_default_effort(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    default = backends.BACKENDS["api"].by_name(DEFAULT_MODEL)
    other = backends.BACKENDS["api"].by_name("claude-sonnet-5-5")
    assert isinstance(default, ClaudeModel)
    assert isinstance(other, ClaudeModel)
    assert (default.effort, other.effort) == ("medium", None)


def test_a_voice_that_cant_be_read_stops_the_run_with_a_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "r.jsonl"
    args = ["--task", "email", "--voice", str(tmp_path / "typo"), "--out", str(out)]
    assert main(args) == 1
    assert "no voice folder" in capsys.readouterr().err
    assert not out.exists()


def test_a_missing_eval_group_says_how_to_install_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def missing(_source: Source) -> Sequence[Mapping[str, Any]]:
        raise ModuleNotFoundError("No module named 'datasets'")

    out = tmp_path / "r.jsonl"
    code = run_prelude.main(
        ["--task", "email", "--count", "4", "--out", str(out)],
        model_for=Models(),
        voice_model=ClaudeModel.from_settings,
        rows=missing,
    )
    assert code == 1
    assert "--group eval" in capsys.readouterr().err
    assert not out.exists()


def test_an_output_that_cant_be_written_stops_the_run_before_any_download(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    read: list[str] = []

    def counted(source: Source) -> Sequence[Mapping[str, Any]]:
        read.append(source.name)
        return rows(source)

    blocker = tmp_path / "file"
    blocker.write_text("")
    code = run_prelude.main(
        ["--task", "email", "--count", "4", "--out", str(blocker / "r.jsonl")],
        model_for=Models(),
        voice_model=ClaudeModel.from_settings,
        rows=counted,
    )
    assert (code, read) == (1, [])
    assert capsys.readouterr().err


def test_a_run_that_stops_on_failures_says_so_and_exits_with_an_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def down(name: str) -> Model:
        def fail(_system: str, _prompt: str) -> str:
            raise ModelUnavailableError("overloaded")

        return FakeModel(answers=fail, name=name)

    out = tmp_path / "r.jsonl"
    code = run_prelude.main(
        ["--task", "summarization", "--count", "5", "--out", str(out)],
        model_for=down,
        voice_model=ClaudeModel.from_settings,
        rows=rows,
    )
    assert code == 1
    assert len(out.read_text().splitlines()) == 3
    assert "stopped after 3 failures in a row" in capsys.readouterr().err


def test_a_run_can_leave_the_articles_out_of_its_records(tmp_path: Path) -> None:
    out = tmp_path / "r.jsonl"
    main(["--task", "summarization", "--count", "5", "--out", str(out), "--no-articles"])
    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert all("article" not in record and record["row"] in range(4) for record in records)


def test_a_run_adds_a_summary_in_markdown_where_its_asked(tmp_path: Path) -> None:
    summary = tmp_path / "summary.md"
    summary.write_text("Earlier.\n")
    args = ["--task", "summarization", "--count", "5", "--seed", "3"]
    main([*args, "--out", str(tmp_path / "r.jsonl"), "--summary", str(summary)])
    text = summary.read_text()
    assert text.startswith("Earlier.\n")
    assert "## PRELUDE: summarization, cold" in text
    assert "| Messages | 5 |" in text
    assert "| Mean cost | 0.0 |" in text
    assert f"| Writer | {DEFAULT_MODEL} |" in text
    assert "| Seed | 3 |" in text
    assert "Switched off" not in text


def test_a_voice_runs_summary_names_the_voice(tmp_path: Path) -> None:
    summary = tmp_path / "summary.md"
    voice = ROOT / "examples" / "voices" / "default"
    args = ["--task", "summarization", "--count", "5", "--voice", str(voice)]
    main([*args, "--out", str(tmp_path / "r.jsonl"), "--summary", str(summary)])
    assert f"## PRELUDE: summarization, in the voice at {voice}" in summary.read_text()
    assert "| Switched off | none |" in summary.read_text()


def test_fetching_only_reads_every_source_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    read: list[str] = []

    def counted(source: Source) -> Sequence[Mapping[str, Any]]:
        read.append(source.name)
        return rows(source)

    def no_models(name: str) -> Model:
        raise AssertionError(f"fetching asked for a model: {name}")

    monkeypatch.chdir(tmp_path)
    code = run_prelude.main(
        ["--task", "email", "--fetch-only"],
        model_for=no_models,
        voice_model=ClaudeModel.from_settings,
        rows=counted,
    )
    assert code == 0
    assert read == ["slf5k", "ccby", "ampere", "paper_tweet"]
    assert list(tmp_path.iterdir()) == []
    assert "4 sources" in capsys.readouterr().out


def test_a_run_needs_somewhere_to_write(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(["--task", "email"])
    assert stopped.value.code == 2
    assert "--out" in capsys.readouterr().err


def test_fetching_without_the_eval_group_says_how_to_install_it(
    capsys: pytest.CaptureFixture[str],
) -> None:
    def missing(_source: Source) -> Sequence[Mapping[str, Any]]:
        raise ModuleNotFoundError("No module named 'datasets'")

    code = run_prelude.main(
        ["--task", "email", "--fetch-only"],
        model_for=Models(),
        voice_model=ClaudeModel.from_settings,
        rows=missing,
    )
    assert code == 1
    assert "--group eval" in capsys.readouterr().err


def test_a_stopped_runs_summary_says_it_stopped(tmp_path: Path) -> None:
    def down(name: str) -> Model:
        def fail(_system: str, _prompt: str) -> str:
            raise ModelUnavailableError("overloaded")

        return FakeModel(answers=fail, name=name)

    summary = tmp_path / "summary.md"
    args = ["--task", "summarization", "--count", "5", "--out", str(tmp_path / "r.jsonl")]
    run_prelude.main(
        [*args, "--summary", str(summary)],
        model_for=down,
        voice_model=ClaudeModel.from_settings,
        rows=rows,
    )
    text = summary.read_text()
    assert "| Mean cost | none |" in text
    assert "Stopped after 3 failures in a row." in text


def test_a_run_that_breaks_off_still_writes_its_summary(tmp_path: Path) -> None:
    calls: list[str] = []

    def breaks(_system: str, _prompt: str) -> str:
        calls.append("call")
        if len(calls) == 4:
            raise RuntimeError("broke off")
        return "Yes."

    summary = tmp_path / "summary.md"
    args = ["--task", "summarization", "--count", "5", "--out", str(tmp_path / "r.jsonl")]
    with pytest.raises(RuntimeError, match="broke off"):
        run_prelude.main(
            [*args, "--summary", str(summary)],
            model_for=lambda name: FakeModel(answers=breaks, name=name),
            voice_model=ClaudeModel.from_settings,
            rows=rows,
        )
    text = summary.read_text()
    assert "| Messages | 1 |" in text
    assert "Broke off after 1 message." in text


def test_a_summary_that_cant_be_written_stops_the_run_before_any_download(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    read: list[str] = []

    def counted(source: Source) -> Sequence[Mapping[str, Any]]:
        read.append(source.name)
        return rows(source)

    out = tmp_path / "r.jsonl"
    code = run_prelude.main(
        ["--task", "email", "--out", str(out), "--summary", str(tmp_path / "no" / "s.md")],
        model_for=Models(),
        voice_model=ClaudeModel.from_settings,
        rows=counted,
    )
    assert (code, read) == (1, [])
    assert not out.exists()
    assert capsys.readouterr().err


def test_the_summary_names_the_models_that_wrote(tmp_path: Path) -> None:
    def fallback(name: str) -> Model:
        return FakeModel(answers=answer, name=f"{name}-fallback")

    summary = tmp_path / "summary.md"
    args = ["--task", "summarization", "--count", "5", "--out", str(tmp_path / "r.jsonl")]
    run_prelude.main(
        [*args, "--summary", str(summary)],
        model_for=fallback,
        voice_model=ClaudeModel.from_settings,
        rows=rows,
    )
    text = summary.read_text()
    assert f"| Writer | {DEFAULT_MODEL}-fallback |" in text
    assert f"| User | {DEFAULT_MODEL}-fallback |" in text


def revising(_system: str, prompt: str) -> str:
    if prompt.endswith("Please answer yes or no."):
        return "No."
    if "Please revise" in prompt:
        return "What the user wrote."
    return "Some text."


def test_the_samples_agent_rewrites_after_each_users_revisions(tmp_path: Path) -> None:
    models: dict[str, FakeModel] = {}

    def made(name: str) -> Model:
        models[name] = models.get(name) or FakeModel(answers=revising, name=name)
        return models[name]

    summary = tmp_path / "summary.md"
    args = ["--task", "summarization", "--count", "10", "--out", str(tmp_path / "r.jsonl")]
    code = run_prelude.main(
        [*args, "--samples", "--summary", str(summary)],
        model_for=made,
        voice_model=lambda settings: made(f"voice:{settings.name}:{settings.model}"),
        rows=rows,
    )
    assert code == 0
    systems = [system for system, _ in models["voice:samples:None"].calls]
    assert len(systems) == 5
    assert all("<sample>\nWhat the user wrote.\n</sample>" in system for system in systems)
    text = summary.read_text()
    assert "## PRELUDE: summarization, with samples of each user's writing" in text
    assert "| Rewritten | 5 |" in text
    assert "| Rewriter | voice:samples:None |" in text


def test_samples_and_a_voice_dont_go_together(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    voice = ROOT / "examples" / "voices" / "default"
    with pytest.raises(SystemExit) as stopped:
        main(
            [
                "--task",
                "email",
                "--out",
                str(tmp_path / "r.jsonl"),
                "--samples",
                "--voice",
                str(voice),
            ]
        )
    assert stopped.value.code == 2
    assert "not allowed with" in capsys.readouterr().err


def test_the_subscription_is_the_default_and_runs_through_claude_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    binary = fake_claude.make(tmp_path / "bin")
    monkeypatch.setenv("VOICE_LEARNER_CLAUDE_CODE", str(binary))
    summary = tmp_path / "summary.md"
    args = ["--task", "summarization", "--count", "5", "--out", str(tmp_path / "r.jsonl")]
    assert run_prelude.main([*args, "--summary", str(summary)], rows=rows) == 0
    assert len(fake_claude.calls(binary)) >= 10
    assert "| Backend | subscription |" in summary.read_text()


def test_the_api_backend_uses_the_api_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []

    def api(name: str) -> Model:
        asked.append(name)
        return FakeModel(answers=answer, name=name)

    monkeypatch.setitem(backends.BACKENDS, "api", Backend(api, ClaudeModel.from_settings))
    args = ["--task", "summarization", "--count", "5", "--out", str(tmp_path / "r.jsonl")]
    assert run_prelude.main([*args, "--backend", "api"], rows=rows) == 0
    assert asked == [DEFAULT_MODEL, DEFAULT_MODEL]


def test_claude_code_is_the_subscriptions_model_with_its_default_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VOICE_LEARNER_CLAUDE_CODE", str(fake_claude.make(tmp_path / "bin")))
    default = backends.BACKENDS["subscription"].by_name(DEFAULT_MODEL)
    other = backends.BACKENDS["subscription"].by_name("claude-sonnet-5-5")
    assert isinstance(default, ClaudeCodeModel)
    assert isinstance(other, ClaudeCodeModel)
    assert (default.effort, other.effort) == ("medium", None)


def test_a_learning_run_keeps_a_voice_per_user_and_learns_their_edits(tmp_path: Path) -> None:
    voices = tmp_path / "voices"
    summary = tmp_path / "summary.md"
    args = ["--task", "summarization", "--count", "10", "--out", str(tmp_path / "r.jsonl")]
    code = run_prelude.main(
        [*args, "--learn", str(voices), "--summary", str(summary)],
        model_for=lambda name: FakeModel(answers=revising, name=name),
        voice_model=lambda settings: FakeModel(answers=revising, name=f"voice:{settings.name}"),
        rows=rows,
    )
    assert code == 0
    assert "| Switched off | ask_broken_rules, judgments, inferences |" in summary.read_text()
    folders = sorted(path.parent for path in voices.rglob("voice.toml"))
    assert len(folders) == 5
    names = set()
    for folder in folders:
        settings = parse_settings((folder / "voice.toml").read_text(), default_name="x")
        names.add(settings.name)
        assert settings == replace(LEARNING, name=settings.name)
        # A revision past recognition is a paragraph cut and a paragraph added: two pairs.
        assert len((folder / "pairs.jsonl").read_text().splitlines()) == 2
    assert len(names) == 5
    assert any("/" in name for name in names)
    assert all("/" not in folder.name for folder in folders)
    text = summary.read_text()
    assert f"## PRELUDE: summarization, learning a voice per user in {voices}" in text
    # Each user has two messages: the first goes cold, and the voice holds nothing by the second.
    assert "| Rewritten | 0 |" in text
    assert f"| Rewriter | {DEFAULT_MODEL} |" in text
    assert "| Learning failed | 0 |" in text


def test_a_learning_run_wont_write_into_a_folder_that_exists(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    voices = tmp_path / "voices"
    voices.mkdir()
    args = ["--task", "email", "--count", "4", "--out", str(tmp_path / "r.jsonl")]
    assert main([*args, "--learn", str(voices)]) == 1
    assert "exists" in capsys.readouterr().err
    assert not (tmp_path / "r.jsonl").exists()


def test_learning_and_a_voice_dont_go_together(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(["--task", "email", "--out", "r.jsonl", "--samples", "--learn", str(tmp_path / "v")])
    assert stopped.value.code == 2
    assert "not allowed with" in capsys.readouterr().err


def test_a_learning_run_that_cant_start_leaves_no_voices_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    voices = tmp_path / "voices"
    args = ["--task", "email", "--count", "1", "--out", str(tmp_path / "r.jsonl")]
    assert main([*args, "--learn", str(voices)]) == 1
    assert not voices.exists()
    assert capsys.readouterr().err


def test_two_users_whose_names_read_the_same_as_folders_get_folders_of_their_own(
    tmp_path: Path,
) -> None:
    store_for = run_prelude.voices(tmp_path / "voices")
    first = store_for("a/b")
    second = store_for("a-b")
    third = store_for("a/b")
    assert isinstance(first, VoiceFolder)
    assert isinstance(second, VoiceFolder)
    assert isinstance(third, VoiceFolder)
    assert first.path != second.path
    assert first.path == third.path
    assert first.load().settings.name == "a/b"
    assert second.load().settings.name == "a-b"
