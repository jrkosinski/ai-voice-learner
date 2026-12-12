r"""Run PRELUDE's benchmark against an agent, and keep a record of every message.

    uv run --group eval python eval/run_prelude.py --task summarization --count 200 --seed 0 \
        --out runs/summarization-cold-0.jsonl

Without `--voice`, `--samples` or `--learn`, the user edits the model's cold answer. With `--voice
FOLDER`, it edits that answer rewritten in the voice; with `--samples`, rewritten after samples of
that user's own writing, the texts they revised earlier in the run; with `--learn FOLDER`, rewritten
in a voice learned from that user's edits as the run goes, one voice folder per user under FOLDER.
Each message's record goes into `--out` as a line of JSON the moment it's done; a run cut short
keeps what it finished. A run never writes over an earlier one, nor into a voices folder that
exists. The summary at the end gives the mean cost and the tokens the writer and the user
used; `--summary` adds it, as Markdown, to the end of a file, even when the run breaks off.

`--no-articles` leaves each article out of its record, which names the source and the row that find
it again. `--fetch-only` downloads every source of the task and stops, calling no model.

Claude Opus 5.5 writes the cold answer and plays the user unless `--model` or `--user-model` names
another. A voice rewrites with the model and effort its settings name, as the package does. The
models run on the person's Claude subscription through Claude Code (`--backend subscription`, the
default), or on an API key (`--backend api`).

The command exits 1 when a run can't start, when every message failed, or when the run stopped
after failures in a row. `eval/README.md` has what's measured and how it departs from the paper.
"""

from __future__ import annotations

import argparse
import contextlib
import itertools
import sys
import zipfile
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

from voice_eval.prelude import hub
from voice_eval.prelude.agents import LEARNING, Agent, Cold, InVoice, Learning, Samples
from voice_eval.prelude.run import STOP_AFTER, Record, Summary, run, summarize
from voice_eval.prelude.sources import Row, Source
from voice_eval.prelude.tasks import TASKS, Task, sample
from voice_eval.prelude.user import SimulatedUser
from voice_eval.settings import toml
from voice_learner.adapters.claude import DEFAULT_EFFORT, DEFAULT_MODEL, ClaudeModel
from voice_learner.adapters.claude_code import ClaudeCodeModel
from voice_learner.adapters.voice_folder import SETTINGS, VoiceFolder
from voice_learner.core.voice import Settings, Voice
from voice_learner.ports.model import Model, ModelError, Usage
from voice_learner.ports.voices import VoiceStore

INSTALL = "the eval's packages are in its group: uv run --group eval python eval/run_prelude.py"
SOURCE_ERRORS = (ValueError, OSError, zipfile.BadZipFile, ImportError)


def claude(name: str) -> Model:
    """Claude on an API key, by model name, at the default effort for the default model."""
    return ClaudeModel(model=name, effort=DEFAULT_EFFORT if name == DEFAULT_MODEL else None)


def claude_code(name: str) -> Model:
    """Claude through Claude Code, on the subscription, at the default model's default effort."""
    return ClaudeCodeModel(model=name, effort=DEFAULT_EFFORT if name == DEFAULT_MODEL else None)


# Each backend's model by name, and a voice's model from its settings.
BACKENDS: dict[str, tuple[Callable[[str], Model], Callable[[Settings], Model]]] = {
    "subscription": (claude_code, ClaudeCodeModel.from_settings),
    "api": (claude, ClaudeModel.from_settings),
}


def main(
    argv: list[str],
    *,
    model_for: Callable[[str], Model] | None = None,
    voice_model: Callable[[Settings], Model] | None = None,
    rows: Callable[[Source], Sequence[Row]] = hub.rows,
) -> int:
    """Run the benchmark as `argv` asks. Returns the exit code."""
    parser = argparse.ArgumentParser(description="Run PRELUDE's benchmark against an agent.")
    parser.add_argument("--task", choices=sorted(TASKS), required=True)
    rewrite = parser.add_mutually_exclusive_group()
    rewrite.add_argument("--voice", type=Path, help="a voice folder to rewrite the answers in")
    rewrite.add_argument(
        "--samples", action="store_true", help="rewrite after samples of each user's writing"
    )
    rewrite.add_argument(
        "--learn", type=Path, help="learn a voice per user from their edits, kept in this folder"
    )
    parser.add_argument("--count", type=int, default=200, help="messages to draw (200)")
    parser.add_argument("--seed", type=int, default=0, help="the sample's seed (0)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="the cold answer's model")
    parser.add_argument("--user-model", default=DEFAULT_MODEL, help="the user's model")
    parser.add_argument(
        "--backend",
        choices=sorted(BACKENDS),
        default="subscription",
        help="Claude through Claude Code on the subscription, or on an API key (subscription)",
    )
    parser.add_argument("--out", type=Path, help="the JSON lines file to write")
    parser.add_argument("--summary", type=Path, help="a file to add the summary to, as Markdown")
    parser.add_argument("--no-articles", action="store_true", help="leave articles out of records")
    parser.add_argument("--fetch-only", action="store_true", help="download the sources and stop")
    args = parser.parse_args(argv)

    task = TASKS[args.task]
    model_for = model_for or BACKENDS[args.backend][0]
    voice_model = voice_model or BACKENDS[args.backend][1]
    if args.fetch_only:
        return _fetch(task, rows)
    if args.out is None:
        parser.error("--out is needed, unless --fetch-only")
    out: Path = args.out
    if out.exists():
        return _stop(f"{out} exists; a run doesn't write over an earlier one")
    if args.learn is not None and args.learn.exists():
        return _stop(f"{args.learn} exists; a run doesn't write into an earlier one's voices")

    with contextlib.ExitStack() as files:
        voice: Voice | None = None
        try:
            cold = Cold(model_for(args.model))
            # A samples rewrite uses the model and effort a voice that names none gets.
            agent: Agent = (
                Samples(cold, voice_model(Settings(name="samples"))) if args.samples else cold
            )
            if args.voice:
                voice = VoiceFolder(args.voice).load()
                agent = InVoice(cold, voice_model(voice.settings), voice)
            if args.learn:
                agent = Learning(cold, voice_model(LEARNING), voices(args.learn))
            user = SimulatedUser(model_for(args.user_model), task)
            summary_file = (
                files.enter_context(args.summary.open("a", encoding="utf-8"))
                if args.summary
                else None
            )
            out.parent.mkdir(parents=True, exist_ok=True)
            file = files.enter_context(out.open("x", encoding="utf-8"))
        except (ModelError, ValueError, OSError) as error:
            return _stop(str(error))
        try:
            messages = sample(task, count=args.count, seed=args.seed, rows=rows)
        except SOURCE_ERRORS as error:
            file.close()
            out.unlink()
            return _stop(_source_error(error))

        records: list[Record] = []
        finished = False
        try:
            for record in run(task, messages, agent, user):
                file.write(record.to_json(articles=not args.no_articles) + "\n")
                file.flush()
                records.append(record)
            finished = True
        finally:
            summary = summarize(records)
            stopped = finished and len(records) < len(messages)
            if summary_file is not None:
                note = _note(records, finished=finished, stopped=stopped)
                summary_file.write(markdown(summary, records, args, voice, note=note))

    sys.stdout.write(describe(summary) + "\n")
    if stopped:
        return _stop(f"stopped after {STOP_AFTER} failures in a row")
    return 0 if summary.mean_cost is not None else 1


def voices(folder: Path) -> Callable[[str], VoiceStore]:
    """A voice folder per user under `folder`, made empty with the learning agent's settings.

    The folder is made with the first user's, after the run has started, and a run that fails to
    start leaves nothing. A source's name can hold a slash, as a Hugging Face data set's does; the
    folder's name has a dash there, a number after it when another user's name reads the same, and
    the voice keeps the name.
    """
    named: dict[str, str] = {}

    def store_for(user: str) -> VoiceStore:
        name = user.replace("/", "-")
        for number in itertools.count(2):
            if named.setdefault(name, user) == user:
                break
            name = f"{user.replace('/', '-')}-{number}"
        path = folder / name
        if not path.exists():
            path.mkdir(parents=True)
            (path / SETTINGS).write_text(toml(replace(LEARNING, name=user)), encoding="utf-8")
        return VoiceFolder(path)

    return store_for


def describe(summary: Summary) -> str:
    """The summary in two lines."""
    mean = "no mean cost" if summary.mean_cost is None else f"mean cost {summary.mean_cost:.1f}"
    return (
        f"{summary.messages} messages, {summary.failed} failed, {summary.accepted} accepted as "
        f"written; {mean}\nwriter: {_tokens(summary.writer)}; user: {_tokens(summary.user)}"
    )


def markdown(
    summary: Summary,
    records: Sequence[Record],
    args: argparse.Namespace,
    voice: Voice | None,
    *,
    note: str = "",
) -> str:
    """The run's summary and settings as a Markdown section, for a CI job's summary.

    The models named are those that wrote, from the records, which can include a fallback; the
    ones asked for stand in when nothing was written.
    """
    agent = (
        f"in the voice at {args.voice}"
        if voice
        else "with samples of each user's writing"
        if args.samples
        else f"learning a voice per user in {args.learn}"
        if args.learn
        else "cold"
    )
    mean = "none" if summary.mean_cost is None else f"{summary.mean_cost:.1f}"
    rows = [
        ("Messages", str(summary.messages)),
        ("Failed", str(summary.failed)),
        ("Accepted as written", str(summary.accepted)),
        ("Mean cost", mean),
        ("Writer", _models([record.draft_model for record in records], args.model)),
    ]
    if voice or args.samples or args.learn:
        asked = (voice.settings.model if voice else None) or DEFAULT_MODEL
        rewrites = [record.model for record in records if record.rewritten]
        rows.append(("Rewritten", str(summary.rewritten)))
        rows.append(("Rewriter", _models(rewrites, asked)))
    if args.learn:
        rows.append(("Learning failed", str(summary.unlearned)))
    rows += [
        ("User", _models([record.user_model for record in records], args.user_model)),
        ("Backend", args.backend),
        ("Seed", str(args.seed)),
        ("Writer's tokens", _tokens(summary.writer)),
        ("User's tokens", _tokens(summary.user)),
    ]
    table = "\n".join(f"| {name} | {value} |" for name, value in rows)
    ending = f"\n{note}\n" if note else ""
    return f"\n## PRELUDE: {args.task}, {agent}\n\n| | |\n|---|---|\n{table}\n{ending}"


def _note(records: Sequence[Record], *, finished: bool, stopped: bool) -> str:
    if not finished:
        count = len(records)
        return f"Broke off after {count} message{'' if count == 1 else 's'}."
    return f"Stopped after {STOP_AFTER} failures in a row." if stopped else ""


def _models(found: Sequence[str | None], asked: str) -> str:
    counts = Counter(name for name in found if name)
    if not counts:
        return asked
    if len(counts) == 1:
        return next(iter(counts))
    return ", ".join(f"{name} ({count})" for name, count in counts.most_common())


def _fetch(task: Task, rows: Callable[[Source], Sequence[Row]]) -> int:
    try:
        for source, _ in task.users:
            rows(source)
    except SOURCE_ERRORS as error:
        return _stop(_source_error(error))
    sys.stdout.write(f"{task.name}: {len(task.users)} sources read\n")
    return 0


def _source_error(error: Exception) -> str:
    return f"{error}; {INSTALL}" if isinstance(error, ImportError) else str(error)


def _stop(message: str) -> int:
    sys.stderr.write(f"{message}\n")
    return 1


def _tokens(usage: Usage) -> str:
    return (
        f"{usage.input_tokens} tokens in ({usage.cache_read_tokens} read from the cache), "
        f"{usage.output_tokens} out"
    )


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
