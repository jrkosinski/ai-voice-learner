r"""Draw the README's past-edits chart from a run's trials.

    uv run python eval/chart.py \\
        --trials ~/.local/share/ai-voice-learner/evals/past-edits/runs/<run>/trials.jsonl

It reads the trials, takes the mean of each arm over the pairs every arm finished, and writes two
SVG files, `<out>-light.svg` and `<out>-dark.svg`, `docs/past-edits-light.svg` and its dark twin
by default, for the README's `<picture>`. The chart holds the means and the count alone; the
trials, which quote the owner's writing, stay where they are. `--date` is the date drawn under the
title, today's unless given.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from voice_eval.chart import Bar, svg
from voice_eval.past_edits.harness import Trial, summarize
from voice_learner.ports.model import Usage

ARMS = ("Cold draft", "In the voice", "After samples")


def main(argv: list[str]) -> int:
    """Draw as `argv` asks. Returns the exit code."""
    parser = argparse.ArgumentParser(description="Draw the past-edits chart from a run's trials.")
    parser.add_argument("--trials", type=Path, required=True, help="a run's trials.jsonl")
    parser.add_argument(
        "--out", type=Path, default=Path("docs/past-edits"), help="the files' path, less -light.svg"
    )
    parser.add_argument("--date", help="the date drawn under the title (today)")
    args = parser.parse_args(argv)

    try:
        trials = read(args.trials)
    except (OSError, ValueError) as error:
        return _stop(str(error))
    summary = summarize(trials)
    if summary.cold is None or summary.voice is None or summary.samples is None:
        return _stop(f"no pair scored every way in {args.trials}; nothing to draw")
    date = args.date or _today()
    pairs = f"{summary.scored} held-out pair{'' if summary.scored == 1 else 's'}"
    bars = [
        Bar(ARMS[0], summary.cold),
        Bar(ARMS[1], summary.voice),
        Bar(ARMS[2], summary.samples),
    ]
    written = []
    for mode in ("light", "dark"):
        path = args.out.with_name(f"{args.out.name}-{mode}.svg")
        text = svg(
            bars,
            title=f"Edit cost on {pairs}, mean tokens",
            subtitle=f"Lower is less for the writer to change. Measured {date}.",
            mode=mode,
        )
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        except OSError as error:
            return _stop(str(error))
        written.append(str(path))
    sys.stdout.write(
        f"{summary.scored} pairs scored every way; cold {summary.cold:.1f}, in the voice "
        f"{summary.voice:.1f}, after samples {summary.samples:.1f}; written to "
        f"{', '.join(written)}\n"
    )
    return 0


def read(path: Path) -> list[Trial]:
    """The trials in a run's file, refusing a line that isn't one, by number."""
    trials = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            record["writer"] = Usage(**record.get("writer", {}))
            trials.append(Trial(**record))
        except (ValueError, TypeError) as error:
            raise ValueError(f"{path}, line {number}: not a trial: {error}") from error
    return trials


def _today() -> str:
    now = datetime.now(UTC)
    return f"{now.day} {now:%B %Y}"


def _stop(message: str) -> int:
    sys.stderr.write(f"{message}\n")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
