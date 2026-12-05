"""The package declares its version, imports part by part, and imports without being installed."""

import importlib
import os
import subprocess
import sys
import tomllib
from importlib.metadata import PackageNotFoundError
from pathlib import Path

import pytest

import voice_learner

ROOT = Path(__file__).resolve().parents[1]


def test_version_matches_pyproject() -> None:
    with (ROOT / "pyproject.toml").open("rb") as file:
        declared = tomllib.load(file)["project"]["version"]
    assert voice_learner.__version__ == declared


def test_version_falls_back_when_nothing_is_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    def not_installed(name: str) -> str:
        raise PackageNotFoundError(name)

    monkeypatch.setattr(voice_learner, "version", not_installed)
    assert voice_learner.__version__ == voice_learner.UNKNOWN_VERSION


def test_other_missing_attributes_still_raise() -> None:
    with pytest.raises(AttributeError, match="no_such_thing"):
        _ = voice_learner.no_such_thing


@pytest.mark.parametrize("part", ["core", "ports", "adapters"])
def test_part_imports_and_says_what_it_is(part: str) -> None:
    module = importlib.import_module(f"voice_learner.{part}")
    assert module.__doc__


def test_the_core_imports_without_the_distribution_installed() -> None:
    # -S skips site-packages, where the installed metadata lives; only the source is on the path.
    script = "import voice_learner.core, voice_learner; print(voice_learner.__version__)"
    result = subprocess.run(
        [sys.executable, "-S", "-c", script],
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "0+unknown"
