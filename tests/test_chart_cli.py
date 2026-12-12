"""The command line that draws the past-edits chart from a run's trials."""

import json
from pathlib import Path

import pytest

import chart
from voice_eval.past_edits.harness import Trial
from voice_learner.ports.model import Usage


def write_trials(path: Path, trials: list[Trial]) -> Path:
    path.write_text("".join(trial.to_json() + "\n" for trial in trials), encoding="utf-8")
    return path


TRIALS = [
    Trial(0, "a", None, "B.", "A.", 10, voice="V", voice_cost=6, samples="S", samples_cost=14),
    Trial(1, "b", None, "B.", "A.", 14, voice="V", voice_cost=8, samples="S", samples_cost=12),
    Trial(2, "c", None, "B.", "A.", 30, voice_error="refused", samples="S", samples_cost=1),
]


def test_the_chart_is_drawn_in_both_modes_from_the_scored_trials(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    trials = write_trials(tmp_path / "trials.jsonl", TRIALS)
    out = tmp_path / "docs" / "past-edits"
    assert (
        chart.main(["--trials", str(trials), "--out", str(out), "--date", "12 December 2026"]) == 0
    )
    light = (tmp_path / "docs" / "past-edits-light.svg").read_text()
    dark = (tmp_path / "docs" / "past-edits-dark.svg").read_text()
    assert ">12.0<" in light
    assert ">7.0<" in light
    assert ">13.0<" in light
    assert "2 held-out pairs" in light
    assert "12 December 2026" in light
    assert "#efefef" in dark
    assert "2 pairs scored every way; cold 12.0, in the voice 7.0, after samples 13.0" in (
        capsys.readouterr().out
    )


def test_trials_with_nothing_scored_stop_the_drawing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    trials = write_trials(tmp_path / "trials.jsonl", [TRIALS[2]])
    assert chart.main(["--trials", str(trials), "--out", str(tmp_path / "c")]) == 1
    assert "no pair scored every way" in capsys.readouterr().err
    assert not (tmp_path / "c-light.svg").exists()


def test_trials_that_cant_be_read_stop_the_drawing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert chart.main(["--trials", str(tmp_path / "none.jsonl"), "--out", str(tmp_path / "c")]) == 1
    assert "none.jsonl" in capsys.readouterr().err
    bad = tmp_path / "bad.jsonl"
    bad.write_text("not json\n")
    assert chart.main(["--trials", str(bad), "--out", str(tmp_path / "c")]) == 1
    assert "line 1" in capsys.readouterr().err


def test_a_line_that_isnt_a_trial_is_refused_by_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    odd = tmp_path / "odd.jsonl"
    odd.write_text(TRIALS[0].to_json() + "\n" + json.dumps({"cold": "many"}) + "\n")
    assert chart.main(["--trials", str(odd), "--out", str(tmp_path / "c")]) == 1
    assert "line 2" in capsys.readouterr().err


def test_the_date_is_the_run_folders_when_it_has_one(tmp_path: Path) -> None:
    run = tmp_path / "2026-12-12T11-54-01Z"
    run.mkdir()
    trials = write_trials(run / "trials.jsonl", TRIALS)
    assert chart.main(["--trials", str(trials), "--out", str(tmp_path / "c")]) == 0
    assert "Measured 12 December 2026." in (tmp_path / "c-light.svg").read_text()


def test_the_date_is_the_files_last_change_otherwise(tmp_path: Path) -> None:
    import os
    from datetime import UTC, datetime

    trials = write_trials(tmp_path / "trials.jsonl", TRIALS)
    when = datetime(2026, 11, 3, 12, 0, tzinfo=UTC).timestamp()
    os.utime(trials, (when, when))
    assert chart.main(["--trials", str(trials), "--out", str(tmp_path / "c")]) == 0
    assert "Measured 3 November 2026." in (tmp_path / "c-light.svg").read_text()


def test_a_line_of_json_that_isnt_an_object_is_refused_by_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    odd = tmp_path / "odd.jsonl"
    odd.write_text(TRIALS[0].to_json() + "\n[1, 2]\nnull\n")
    assert chart.main(["--trials", str(odd), "--out", str(tmp_path / "c")]) == 1
    assert "line 2: not a trial" in capsys.readouterr().err


def test_an_out_spelled_as_a_file_or_a_folder_lands_where_it_was_meant(tmp_path: Path) -> None:
    trials = write_trials(tmp_path / "trials.jsonl", TRIALS)
    folder = tmp_path / "docs"
    folder.mkdir()
    assert chart.main(["--trials", str(trials), "--out", str(folder)]) == 0
    assert (folder / "past-edits-light.svg").exists()
    assert chart.main(["--trials", str(trials), "--out", str(tmp_path / "x" / "cost.svg")]) == 0
    assert (tmp_path / "x" / "cost-light.svg").exists()
    assert not (tmp_path / "x" / "cost.svg-light.svg").exists()


def test_the_output_gives_the_alt_text_and_the_counts_to_paste(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    trials = write_trials(tmp_path / "trials.jsonl", TRIALS)
    assert chart.main(["--trials", str(trials), "--out", str(tmp_path / "c")]) == 0
    said = capsys.readouterr().out
    assert "the voice cost less than the cold draft on 2 of 2; the samples cost more on 1 of 2" in (
        said
    )
    assert (
        'alt="Edit cost on 2 held-out pairs, mean tokens: 12.0 for the cold draft, 7.0 in the '
        'voice, 13.0 after samples"' in said
    )


def test_a_trials_usage_doesnt_matter_to_the_chart(tmp_path: Path) -> None:
    trial = Trial(
        0,
        "a",
        None,
        "B.",
        "A.",
        4,
        voice="V",
        voice_cost=2,
        samples="S",
        samples_cost=3,
        writer=Usage(output_tokens=9),
    )
    trials = write_trials(tmp_path / "trials.jsonl", [trial])
    assert chart.main(["--trials", str(trials), "--out", str(tmp_path / "c")]) == 0
    assert "on 1 held-out pair," in (tmp_path / "c-light.svg").read_text()
