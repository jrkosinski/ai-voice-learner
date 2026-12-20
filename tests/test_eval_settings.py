"""A voice's settings written back as `voice.toml`, for the voices the evals make."""

from dataclasses import replace

import pytest

from voice_eval.settings import switched_off, toml
from voice_learner.core.documents import VoiceFormatError
from voice_learner.core.voice import Settings, parse_settings


def test_the_defaults_read_back_as_they_were_written() -> None:
    settings = Settings(name="mine")
    assert parse_settings(toml(settings), default_name="other") == settings


def test_every_setting_reads_back() -> None:
    settings = Settings(
        name="a user's voice",
        graduate_after=2,
        model="claude-x",
        effort="low",
        cut_pass=False,
        read_reasons=False,
        ask_broken_rules=False,
        count_bans=False,
        count_swaps=False,
        graduation="automatic",
        replays=0,
        judgments=0,
        inferences=0,
    )
    assert parse_settings(toml(settings), default_name="other") == settings


def test_the_switches_off_are_named_in_the_settings_order() -> None:
    assert switched_off(Settings(name="mine")) == []
    off = Settings(
        name="mine", cut_pass=False, count_swaps=False, replays=0, judgments=0, inferences=0
    )
    assert switched_off(off) == ["cut_pass", "count_swaps", "replays", "judgments", "inferences"]


def test_a_name_with_a_quote_in_it_is_kept_whole() -> None:
    settings = Settings(name='the "default"')
    assert parse_settings(toml(settings), default_name="other").name == 'the "default"'


def test_a_voice_that_names_no_model_gets_no_model_table() -> None:
    assert "[model]" not in toml(Settings(name="mine"))
    assert "[model]" in toml(replace(Settings(name="mine"), effort="high"))


def test_a_setting_the_package_wouldnt_read_isnt_written() -> None:
    with pytest.raises(VoiceFormatError):
        parse_settings(
            toml(Settings(name="mine", graduation="automatic")).replace("automatic", "x"),
            default_name="o",
        )
