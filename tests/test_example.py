"""The README's example: one request drafted cold and in a voice."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

import draft_example
from fakes import FakeModel
from voice_eval.example import Example, example, markdown
from voice_learner.core.documents import parse_essence, parse_rules
from voice_learner.core.voice import Settings, Voice
from voice_learner.core.writing import DRAFT, system_prompt, tagged
from voice_learner.ports.model import Model

WHEN = datetime(2026, 12, 12, 15, 0, tzinfo=UTC)
ROOT = Path(__file__).resolve().parents[1]
REQUEST = "A note to the team: the release moves from Friday to Wednesday."


def make_voice(*, cut_pass: bool = False) -> Voice:
    return Voice(
        Settings(name="mine", cut_pass=cut_pass),
        parse_rules("## Short\n\nShort sentences.\n"),
        parse_essence(""),
        "",
    )


def test_the_request_is_drafted_cold_and_in_the_voice() -> None:
    cold = FakeModel(answers=["  The cold draft.\n"], name="cold-model")
    writer = FakeModel(answers=["In the voice."], name="voice-model")
    done = example(REQUEST, voice=make_voice(), cold_model=cold, voice_model=writer, now=WHEN)
    assert done == Example(
        request=REQUEST,
        cold="The cold draft.",
        cold_model="cold-model",
        in_voice="In the voice.",
        voice_model="voice-model",
        usage=done.usage,
    )
    system, prompt = cold.calls[0]
    assert system == ""
    assert prompt.startswith(REQUEST)
    assert "Reply with the text alone" in prompt
    system, prompt = writer.calls[0]
    assert system == system_prompt(make_voice())
    assert prompt == DRAFT.format(request=tagged("request", REQUEST))


def test_the_voice_draft_runs_the_cut_pass_when_the_voice_does() -> None:
    writer = FakeModel(answers=["In the voice now.", "In the voice."])
    done = example(
        REQUEST,
        voice=make_voice(cut_pass=True),
        cold_model=FakeModel(answers=["Cold."]),
        voice_model=writer,
        now=WHEN,
    )
    assert done.in_voice == "In the voice."
    assert len(writer.calls) == 2


def test_an_empty_request_is_refused() -> None:
    with pytest.raises(ValueError, match="asks for nothing"):
        example("  ", voice=make_voice(), cold_model=FakeModel(), voice_model=FakeModel(), now=WHEN)


def test_an_empty_cold_draft_is_refused() -> None:
    with pytest.raises(ValueError, match="cold draft came back empty"):
        example(
            REQUEST,
            voice=make_voice(),
            cold_model=FakeModel(answers=["  "]),
            voice_model=FakeModel(answers=["In the voice."]),
            now=WHEN,
        )


def test_the_markdown_holds_the_request_both_drafts_and_the_models() -> None:
    done = example(
        REQUEST,
        voice=make_voice(),
        cold_model=FakeModel(answers=["Cold."], name="cold-model"),
        voice_model=FakeModel(answers=["Warm."], name="voice-model"),
        now=WHEN,
    )
    text = markdown(done, voice="examples/voices/default", when=WHEN)
    assert text.startswith("# One Request, Drafted Cold and in the Voice\n")
    assert "> " + REQUEST in text
    assert "## Cold\n\nCold.\n" in text
    assert "## In the Voice\n\nWarm.\n" in text
    assert "cold-model" in text
    assert "voice-model" in text
    assert "examples/voices/default" in text
    assert "12 December 2026" in text


def test_a_multiline_draft_is_kept_whole_in_the_markdown() -> None:
    done = Example(REQUEST, "One.\n\nTwo.", "m", "Uno.\n\n- Dos.", "m", usage=None)  # type: ignore[arg-type]
    text = markdown(done, voice="v", when=WHEN)
    assert "## Cold\n\nOne.\n\nTwo.\n" in text
    assert "## In the Voice\n\nUno.\n\n- Dos.\n" in text


def test_the_command_writes_the_markdown_and_says_what_it_used(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def scripted(name: str) -> Model:
        return FakeModel(answers=lambda _s, p: f"{name} wrote: {p[:12]}", name=name)

    out = tmp_path / "docs" / "example.md"
    code = draft_example.main(
        [
            "--voice",
            str(ROOT / "examples" / "voices" / "default"),
            "--request",
            REQUEST,
            "--out",
            str(out),
        ],
        cold_model=lambda name: scripted(f"cold:{name}"),
        voice_model=lambda settings: scripted(f"voice:{settings.name}"),
    )
    assert code == 0
    text = out.read_text()
    assert "## Cold\n\ncold:" in text
    assert "## In the Voice\n\nvoice:default wrote:" in text
    assert "written to" in capsys.readouterr().out


def test_a_voice_that_cant_be_read_stops_the_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = draft_example.main(
        ["--voice", str(tmp_path / "none"), "--request", REQUEST, "--out", str(tmp_path / "e.md")],
        cold_model=lambda _name: FakeModel(),
        voice_model=lambda _settings: FakeModel(),
    )
    assert code == 1
    assert "no voice folder" in capsys.readouterr().err


def test_the_request_can_come_from_a_file(tmp_path: Path) -> None:
    request = tmp_path / "request.md"
    request.write_text(REQUEST + "\n")
    out = tmp_path / "e.md"
    code = draft_example.main(
        [
            "--voice",
            str(ROOT / "examples" / "voices" / "default"),
            "--request-file",
            str(request),
            "--out",
            str(out),
        ],
        cold_model=lambda _name: FakeModel(answers=["Cold."]),
        voice_model=lambda _settings: FakeModel(answers=["Warm.", "Warm."]),
    )
    assert code == 0
    assert "> " + REQUEST in out.read_text()


def test_a_model_that_fails_stops_the_command_with_its_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from voice_learner.ports.model import ModelRefusedError

    def refuse(_system: str, _prompt: str) -> str:
        raise ModelRefusedError("refused")

    code = draft_example.main(
        [
            "--voice",
            str(ROOT / "examples" / "voices" / "default"),
            "--request",
            REQUEST,
            "--out",
            str(tmp_path / "e.md"),
        ],
        cold_model=lambda _name: FakeModel(answers=refuse),
        voice_model=lambda _settings: FakeModel(),
    )
    assert code == 1
    assert "refused" in capsys.readouterr().err
    assert not (tmp_path / "e.md").exists()
