"""The Claude Code model: `claude -p` run headless on the person's own login, tested on a fake."""

import os
from pathlib import Path

import pytest

import fake_claude
from voice_learner.adapters.claude_code import ClaudeCodeModel, _version, find_binary
from voice_learner.core.voice import Settings
from voice_learner.ports.model import (
    ModelCutOffError,
    ModelError,
    ModelRefusedError,
    ModelRejectedError,
    ModelUnavailableError,
    Usage,
)


def model(tmp_path: Path, scenario: str = "ok", **kwargs: object) -> tuple[ClaudeCodeModel, Path]:
    binary = fake_claude.make(tmp_path / "bin", scenario)
    return ClaudeCodeModel(binary=str(binary), **kwargs), binary  # type: ignore[arg-type]


def test_an_answer_is_the_result_with_its_usage_and_model(tmp_path: Path) -> None:
    found, _ = model(tmp_path)
    completion = found.complete(system="The voice.", prompt="Write it.")
    assert completion.text == "  Drafted.\n"
    assert completion.usage == Usage(
        input_tokens=3, output_tokens=7, cache_read_tokens=11, cache_write_tokens=13
    )
    assert completion.model == "claude-opus-5-5"


def test_the_call_is_confined_and_takes_the_voice_and_the_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a-key-that-would-bill-the-api")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://elsewhere.example")
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "the-parent-session")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "the-login")
    monkeypatch.setenv("CLAUDE_EFFORT", "xhigh")
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    found, binary = model(tmp_path, effort="high")
    found.complete(system="The voice, at length.", prompt="Write it.")
    call = fake_claude.calls(binary)[0]
    args = call["args"]
    assert isinstance(args, list)
    assert args[:3] == ["-p", "--output-format", "json"]
    for flag in ("--restricted", "--strict-mcp-config", "--no-session-persistence"):
        assert flag in args
    assert args[args.index("--tools") + 1] == ""
    assert args[args.index("--mcp-config") + 1] == '{"mcpServers": {}}'
    assert args[args.index("--model") + 1] == "claude-opus-5-5"
    assert args[args.index("--effort") + 1] == "high"
    assert (call["system"], call["stdin"]) == ("The voice, at length.", "Write it.")
    assert call["cwd"] != str(Path.cwd())
    assert call["env"] == {"CLAUDE_CODE_OAUTH_TOKEN": "the-login"}
    assert not Path(str(call["cwd"])).exists()


def test_an_empty_system_prompt_is_still_one_in_place_of_claude_codes(tmp_path: Path) -> None:
    found, binary = model(tmp_path)
    found.complete(system="", prompt="Write it.")
    assert fake_claude.calls(binary)[0]["system"] == ""


def test_a_model_other_than_the_default_gets_no_effort_unless_asked(tmp_path: Path) -> None:
    found, binary = model(tmp_path, model="claude-sonnet-5-5", effort=None)
    found.complete(system="", prompt="x")
    assert "--effort" not in fake_claude.calls(binary)[0]["args"]  # type: ignore[operator]


@pytest.mark.parametrize("scenario", ["fallback", "both models"])
def test_a_fallback_names_the_model_that_answered(tmp_path: Path, scenario: str) -> None:
    found, _ = model(tmp_path, scenario)
    assert found.complete(system="", prompt="x").model == "claude-sonnet-5-5"


@pytest.mark.parametrize(
    ("scenario", "error", "message"),
    [
        ("404", ModelRejectedError, "selected model"),
        ("401", ModelRejectedError, "Not logged in"),
        ("429", ModelUnavailableError, "usage limit"),
        ("529", ModelUnavailableError, "Overloaded"),
        ("refusal", ModelRefusedError, "declined"),
        ("max_tokens", ModelCutOffError, "cut off"),
        ("not json", ModelUnavailableError, "details on stderr"),
        ("not logged in", ModelRejectedError, "Not logged in"),
        ("login refused", ModelRejectedError, "stored login"),
        ("usage limit", ModelUnavailableError, "usage limit"),
        ("invalid", ModelRejectedError, "invalid"),
        ("empty", ModelError, "no text"),
        ("odd stop", ModelError, "pause_turn"),
        ("execution error", ModelUnavailableError, "boom happened"),
        ("bad bytes", ModelUnavailableError, "JSON"),
    ],
)
def test_each_failure_is_the_ports_error_with_what_it_used(
    tmp_path: Path, scenario: str, error: type[Exception], message: str
) -> None:
    found, _ = model(tmp_path, scenario)
    with pytest.raises(error, match=message):
        found.complete(system="", prompt="x")


def test_a_call_that_runs_too_long_is_unavailable(tmp_path: Path) -> None:
    found, _ = model(tmp_path, "sleep", timeout=0.5)
    with pytest.raises(ModelUnavailableError, match="didn't answer"):
        found.complete(system="", prompt="x")


def test_an_empty_prompt_is_refused_before_anything_runs(tmp_path: Path) -> None:
    found, binary = model(tmp_path)
    with pytest.raises(ModelRejectedError, match="empty prompt"):
        found.complete(system="", prompt="  ")
    assert fake_claude.calls(binary) == []


def test_an_effort_claude_doesnt_take_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="effort"):
        model(tmp_path, effort="extreme")


def test_a_voices_settings_choose_the_model_and_its_effort(tmp_path: Path) -> None:
    binary = str(fake_claude.make(tmp_path / "bin"))
    default = ClaudeCodeModel.from_settings(Settings(name="v"), binary=binary)
    named = ClaudeCodeModel.from_settings(
        Settings(name="v", model="claude-sonnet-5-5", effort="low"), binary=binary
    )
    assert (default.model, default.effort) == ("claude-opus-5-5", "medium")
    assert (named.model, named.effort) == ("claude-sonnet-5-5", "low")


def test_the_binary_named_in_the_environment_comes_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    named = fake_claude.make(tmp_path / "named", version="1.0.0")
    monkeypatch.setenv("VOICE_LEARNER_CLAUDE_CODE", str(named))
    assert find_binary() == str(named)


def test_the_newest_binary_is_found_on_the_path_or_in_the_editor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("VOICE_LEARNER_CLAUDE_CODE", raising=False)
    on_path = fake_claude.make(tmp_path / "path", version="2.0.14")
    extension = tmp_path / "home" / ".vscode" / "extensions" / "anthropic.claude-code-2.1.332"
    newest = fake_claude.make(extension / "resources" / "native-binary", version="2.1.332")
    monkeypatch.setenv("PATH", str(on_path.parent))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert find_binary() == str(newest)


def test_no_claude_code_is_refused_with_how_to_get_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("VOICE_LEARNER_CLAUDE_CODE", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    with pytest.raises(ModelRejectedError, match="Claude Code"):
        ClaudeCodeModel()


def test_a_reply_naming_only_claude_codes_own_small_model_names_the_one_asked_for(
    tmp_path: Path,
) -> None:
    found, _ = model(tmp_path, "housekeeping only")
    assert found.complete(system="", prompt="x").model == "claude-opus-5-5"


def test_a_binary_that_wont_run_loses_to_one_that_will(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("VOICE_LEARNER_CLAUDE_CODE", raising=False)
    working = fake_claude.make(tmp_path / "path", version="2.0.14")
    extension = tmp_path / "home" / ".vscode" / "extensions" / "anthropic.claude-code-9.9.9"
    broken = extension / "resources" / "native-binary" / "claude"
    broken.parent.mkdir(parents=True)
    broken.write_text("not a program", encoding="utf-8")
    monkeypatch.setenv("PATH", str(working.parent))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert find_binary() == str(working)


def test_a_named_binary_that_isnt_there_or_wont_run_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VOICE_LEARNER_CLAUDE_CODE", str(tmp_path / "missing"))
    with pytest.raises(ModelRejectedError, match="can't be run"):
        find_binary()
    plain = tmp_path / "plain"
    plain.write_text("not a program", encoding="utf-8")
    monkeypatch.setenv("VOICE_LEARNER_CLAUDE_CODE", str(plain))
    with pytest.raises(ModelRejectedError, match="can't be run"):
        find_binary()


def test_no_candidate_that_runs_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VOICE_LEARNER_CLAUDE_CODE", raising=False)
    extension = tmp_path / "home" / ".vscode" / "extensions" / "anthropic.claude-code-1"
    broken = extension / "resources" / "native-binary" / "claude"
    broken.parent.mkdir(parents=True)
    broken.write_text("not a program", encoding="utf-8")
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    with pytest.raises(ModelRejectedError, match="Claude Code"):
        find_binary()


def test_a_binary_gone_since_the_model_was_made_is_refused(tmp_path: Path) -> None:
    found, binary = model(tmp_path)
    binary.unlink()
    with pytest.raises(ModelRejectedError, match="can't be run"):
        found.complete(system="", prompt="x")


def test_a_binary_updated_in_place_is_read_again(tmp_path: Path) -> None:
    binary = fake_claude.make(tmp_path / "bin", version="2.1.1")
    assert _version(str(binary)) == (2, 1, 1)
    binary = fake_claude.make(tmp_path / "bin", version="2.1.2")
    os.utime(binary, ns=(1, 1))
    assert _version(str(binary)) == (2, 1, 2)


def test_a_reply_with_no_model_usage_names_the_model_asked_for(tmp_path: Path) -> None:
    found, _ = model(tmp_path)
    assert found._answered_by(None) == "claude-opus-5-5"


def test_a_binary_that_isnt_there_has_no_version(tmp_path: Path) -> None:
    assert _version(str(tmp_path / "gone")) == ()
