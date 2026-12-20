"""Score a writer's held-out edits against the voice learned from the rest of them.

    uv run python eval/run_past_edits.py --rules examples/voices/default

The set is the one `eval/mine_edits.py` writes: `train.jsonl`, the edits mined from a repo's
history, and `test.jsonl`, the curated pairs held out. The voice starts from the rules of the folder
`--rules` names, with the set's training pairs learned in and consolidated once, by hand, when every
pair is in; the model judges nothing in it: the run pays for the replay gate and the rewrites alone.
`--inferences N` has it read what the edits given no reason show too, in up to N calls, and
graduates the preferences they keep showing; without it that's off. An edit that breaks one of the
rules asks no question, which nothing in the run would answer, whatever the rules' settings say.
Each held-out pair is then scored cold, in that voice and after samples of the writer's own
revisions; `eval/README.md` says what each number means and what the measure leaves out.

The run goes in `--out`, by default a folder named for the time under the set's `runs/`, and never
inside a git repo: `voice/`, the voice as built, `trials.jsonl`, one line per held-out pair the
moment it's done, and `summary.md`. `--summary FILE` adds the summary to the end of another file
too. A run never writes over an earlier one.

The rewrites run with the model and effort the rules' settings name, on the person's Claude
subscription through Claude Code (`--backend subscription`, the default) or on an API key
(`--backend api`). The command exits 1 when the run can't start or no pair was scored every way.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from mine_edits import default_out
from voice_eval.backends import BACKENDS, DEFAULT_BACKEND
from voice_eval.mining.git import inside_work_tree
from voice_eval.past_edits.harness import (
    Built,
    Summary,
    Trial,
    build,
    describe,
    latest_samples,
    summarize,
    trials,
)
from voice_eval.settings import switched_off, toml
from voice_learner.adapters.claude import DEFAULT_MODEL
from voice_learner.adapters.pair_file import JsonlPairLog
from voice_learner.adapters.voice_folder import ESSENCE, EXAMPLES, RULES, SETTINGS, VoiceFolder
from voice_learner.core.documents import VoiceFormatError
from voice_learner.core.learning import LearningError
from voice_learner.core.voice import Settings
from voice_learner.ports.model import Model, ModelError, Usage

NAME = "past-edits"
TRAIN = "train.jsonl"
TEST = "test.jsonl"
COPIED = (RULES, ESSENCE, EXAMPLES)


def main(argv: list[str], *, voice_model: Callable[[Settings], Model] | None = None) -> int:
    """Run the eval as `argv` asks. Returns the exit code."""
    parser = argparse.ArgumentParser(
        description="Score a writer's held-out edits against the voice learned from the rest."
    )
    parser.add_argument("--rules", type=Path, required=True, help="the voice folder to start from")
    parser.add_argument("--set", type=Path, default=default_out(), help="the mined set's folder")
    parser.add_argument("--out", type=Path, help="where the run goes (the set's runs/, by time)")
    parser.add_argument(
        "--backend",
        choices=sorted(BACKENDS),
        default=DEFAULT_BACKEND,
        help="Claude through Claude Code on the subscription, or on an API key (subscription)",
    )
    parser.add_argument(
        "--inferences",
        type=_count,
        default=0,
        metavar="N",
        help="read what the edits show in up to N calls; 0, the default, switches it off",
    )
    parser.add_argument("--summary", type=Path, help="a file to add the summary to, as Markdown")
    args = parser.parse_args(argv)
    voice_model = voice_model or BACKENDS[args.backend].for_voice

    folder: Path = args.set
    if not (folder / TRAIN).is_file() or not (folder / TEST).is_file():
        return _stop(f"no pairs at {folder}: {TRAIN} and {TEST}; eval/mine_edits.py makes them")
    out: Path = args.out or folder / "runs" / datetime.now(UTC).strftime("%Y-%m-%dT%H-%M-%SZ")
    if out.exists():
        return _stop(f"{out} exists; a run doesn't write over an earlier one")
    if inside_work_tree(out):
        return _stop(f"{out} is inside a git repo; a run stays outside every repo")
    try:
        rules = VoiceFolder(args.rules).load()
        train = JsonlPairLog(folder / TRAIN).read()
        test = JsonlPairLog(folder / TEST).read()
        # The rules folder's settings, every switch with them but those the build sets. It
        # consolidates once, with the model, when every pair is in: a voice set to graduate after
        # each learn would do it with no model and so without the gate. The model judges nothing.
        # Nothing in the run answers a question, and an edit that breaks a rule would wait behind
        # one for good: the question is off (decision 0026).
        settings = replace(
            rules.settings,
            name=NAME,
            ask_broken_rules=False,
            graduation="manual",
            judgments=0,
            inferences=args.inferences,
        )
        model = voice_model(settings)
        store = _voice(args.rules, out / "voice", settings)
    except (VoiceFormatError, ValueError, OSError, ModelError) as error:
        return _stop(str(error))

    now = datetime.now(UTC)
    try:
        built = build(store, train, model, now=now)
        voice = store.load()
    except (LearningError, VoiceFormatError) as error:
        return _stop(str(error))
    sys.stdout.write(describe(built) + "\n")

    done: list[Trial] = []
    try:
        with (out / "trials.jsonl").open("x", encoding="utf-8") as file:
            scored = trials(
                test,
                voice=voice,
                model=model,
                samples=latest_samples(train),
                now=lambda: datetime.now(UTC),
            )
            for trial in scored:
                file.write(trial.to_json() + "\n")
                file.flush()
                done.append(trial)
    finally:
        summary = summarize(done)
        text = markdown(summary, built, done, args, settings=settings)
        (out / "summary.md").write_text(text, encoding="utf-8")
        if args.summary:
            with args.summary.open("a", encoding="utf-8") as file:
                file.write(text)
    sys.stdout.write(describe(summary) + "\n")
    return 0 if summary.scored else 1


def markdown(
    summary: Summary,
    built: Built,
    done: Sequence[Trial],
    args: argparse.Namespace,
    *,
    settings: Settings,
) -> str:
    """The run's summary and settings as a Markdown section, the switches it had off among them."""
    rewriters = [trial.voice_model for trial in done] + [trial.samples_model for trial in done]
    rows = [
        ("Rules", str(args.rules)),
        ("Training pairs learned", str(built.learned)),
        ("Waiting on a question", str(built.questioned)),
        ("Graduated", ", ".join(built.graduated) or "none"),
        ("Vetoed", ", ".join(built.vetoed) or "none"),
        ("Candidates left", str(built.candidates)),
        ("Scored every way", str(summary.scored)),
        ("Failed", str(summary.failed)),
        ("Mean cost, cold", _mean(summary.cold)),
        ("Mean cost, in the voice", _mean(summary.voice)),
        ("Mean cost, after samples", _mean(summary.samples)),
        ("Rewriter", _models(rewriters, settings.model or DEFAULT_MODEL)),
        ("Switched off", ", ".join(switched_off(settings)) or "none"),
        ("Backend", args.backend),
        ("Writer's tokens", _tokens(built.usage + summary.writer)),
    ]
    table = "\n".join(f"| {name} | {value} |" for name, value in rows)
    pairs = f"{summary.pairs} held-out pair{'' if summary.pairs == 1 else 's'}"
    ending = _list("Skipped by the consolidation", built.problems)
    ending += _list("Went wrong while the edits were read and counted", built.uncounted)
    return f"\n## Past Edits: {pairs}\n\n| | |\n|---|---|\n{table}\n{ending}"


def _list(title: str, problems: Sequence[str]) -> str:
    """The problems under their title, or nothing when there are none."""
    lines = "".join(f"\n- {problem}" for problem in problems)
    return f"\n{title}:\n{lines}\n" if lines else ""


def _count(text: str) -> int:
    """A whole number, 0 or more, from the command line."""
    if not text.isdecimal():
        raise argparse.ArgumentTypeError(f"{text!r} isn't a whole number, 0 or more")
    return int(text)


def _voice(rules: Path, path: Path, settings: Settings) -> VoiceFolder:
    """The voice to build: the rules' documents copied, and the settings written."""
    path.mkdir(parents=True)
    for name in COPIED:
        if (rules / name).is_file():
            shutil.copyfile(rules / name, path / name)
    (path / SETTINGS).write_text(toml(settings), encoding="utf-8")
    return VoiceFolder(path)


def _mean(value: float | None) -> str:
    return "none" if value is None else f"{value:.1f}"


def _models(found: Sequence[str | None], asked: str) -> str:
    counts = Counter(name for name in found if name)
    if not counts:
        return asked
    if len(counts) == 1:
        return next(iter(counts))
    return ", ".join(f"{name} ({count})" for name, count in counts.most_common())


def _tokens(usage: Usage) -> str:
    return (
        f"{usage.input_tokens} tokens in ({usage.cache_read_tokens} read from the cache), "
        f"{usage.output_tokens} out"
    )


def _stop(message: str) -> int:
    sys.stderr.write(f"{message}\n")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
