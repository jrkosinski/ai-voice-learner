r"""Draw the README's past-edits chart from a run's trials.

    uv run python eval/chart.py \\
        --trials ~/.local/share/ai-voice-learner/evals/past-edits/runs/<run>/trials.jsonl

It reads the trials, takes the mean of each arm over the pairs every arm finished, and writes two
SVG files, `<out>-light.svg` and `<out>-dark.svg`, `docs/past-edits-light.svg` and its dark twin
by default, for the README's `<picture>`; `--out` names the pair less the `-light.svg`, and a
folder or a `.svg` name is taken as meant. The chart holds the means and the count alone; the
trials, which quote the owner's writing, stay where they are. The date drawn under the title is
the run's: the date in the run folder's name, or the file's last change, unless `--date` says
another. It prints the alt text for the README's image and the by-pair counts its prose quotes,
which the script doesn't write.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

from voice_eval.chart import Bar, svg
from voice_eval.past_edits.harness import Trial, summarize
from voice_learner.ports.model import Usage

ARMS = ("Cold draft", "In the voice", "After samples")
NAME = "past-edits"
RUN_DATE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")


def main(argv: list[str]) -> int:
    """Draw as `argv` asks. Returns the exit code."""
    parser = argparse.ArgumentParser(description="Draw the past-edits chart from a run's trials.")
    parser.add_argument("--trials", type=Path, required=True, help="a run's trials.jsonl")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("docs") / NAME,
        help="the files' path less -light.svg; a folder gets past-edits in it",
    )
    parser.add_argument("--date", help="the date drawn under the title (the run's)")
    args = parser.parse_args(argv)
    out = _named(args.out)

    try:
        trials = read(args.trials)
        date = args.date or _dated(args.trials)
    except (OSError, ValueError) as error:
        return _stop(str(error))
    summary = summarize(trials)
    if summary.cold is None or summary.voice is None or summary.samples is None:
        return _stop(f"no pair scored every way in {args.trials}; nothing to draw")
    pairs = f"{summary.scored} held-out pair{'' if summary.scored == 1 else 's'}"
    bars = [
        Bar(ARMS[0], summary.cold),
        Bar(ARMS[1], summary.voice),
        Bar(ARMS[2], summary.samples),
    ]
    written = []
    title = f"Edit cost on {pairs}, mean tokens"
    for mode in ("light", "dark"):
        path = out.with_name(f"{out.name}-{mode}.svg")
        text = svg(
            bars,
            title=title,
            subtitle=f"Lower is less for the writer to change. Measured {date}.",
            mode=mode,
        )
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        except OSError as error:
            return _stop(str(error))
        written.append(str(path))
    scored = [t for t in trials if t.voice_cost is not None and t.samples_cost is not None]
    voice_under = sum(t.voice_cost < t.cold for t in scored if t.voice_cost is not None)
    samples_over = sum(t.samples_cost > t.cold for t in scored if t.samples_cost is not None)
    sys.stdout.write(
        f"{summary.scored} pairs scored every way; cold {summary.cold:.1f}, in the voice "
        f"{summary.voice:.1f}, after samples {summary.samples:.1f}; written to "
        f"{', '.join(written)}\n"
        f"the voice cost less than the cold draft on {voice_under} of {summary.scored}; the "
        f"samples cost more on {samples_over} of {summary.scored}\n"
        f'alt="{title}: {summary.cold:.1f} for the cold draft, {summary.voice:.1f} in the voice, '
        f'{summary.samples:.1f} after samples"\n'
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
            if not isinstance(record, dict):
                raise TypeError("not an object")
            record["writer"] = Usage(**record.get("writer", {}))
            trials.append(Trial(**record))
        except (ValueError, TypeError) as error:
            raise ValueError(f"{path}, line {number}: not a trial: {error}") from error
    return trials


def _named(out: Path) -> Path:
    """The files' path less the mode and the suffix, from however `--out` was spelled."""
    if out.is_dir():
        return out / NAME
    return out.with_suffix("") if out.suffix == ".svg" else out


def _dated(trials: Path) -> str:
    """The run's date: the one in its folder's name, or the day the trials last changed."""
    found = RUN_DATE.match(trials.resolve().parent.name)
    if found:
        year, month, day = (int(part) for part in found.groups())
        when = datetime(year, month, day, tzinfo=UTC)
    else:
        when = datetime.fromtimestamp(trials.stat().st_mtime, UTC)
    return f"{when.day} {when:%B %Y}"


def _stop(message: str) -> int:
    sys.stderr.write(f"{message}\n")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
