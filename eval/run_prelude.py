r"""Run PRELUDE's benchmark against an agent, and keep a record of every message.

    uv run --group eval python eval/run_prelude.py --task summarization --count 200 --seed 0 \
        --out runs/summarization-cold-0.jsonl

Without `--voice`, the user edits the model's cold answer. With `--voice FOLDER`, it edits that
answer rewritten in the voice. Each message's record goes into `--out` as a line of JSON the moment
it's done; a run cut short keeps what it finished. A run never writes over an earlier one. The
summary at the end gives the mean cost and the tokens the writer and the user used.

Claude Opus 5.5 writes the cold answer and plays the user unless `--model` or `--user-model` names
another. A voice rewrites with the model and effort its settings name, as the package does. The
models need Anthropic credentials, as the package's do.

The command exits 1 when a run can't start, when every message failed, or when the run stopped
after failures in a row. `eval/README.md` has what's measured and how it departs from the paper.
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path

from voice_eval.prelude import hub
from voice_eval.prelude.agents import Agent, Cold, InVoice
from voice_eval.prelude.run import STOP_AFTER, Record, Summary, run, summarize
from voice_eval.prelude.sources import Row, Source
from voice_eval.prelude.tasks import TASKS, sample
from voice_eval.prelude.user import SimulatedUser
from voice_learner.adapters.claude import DEFAULT_EFFORT, DEFAULT_MODEL, ClaudeModel
from voice_learner.adapters.voice_folder import VoiceFolder
from voice_learner.core.voice import Settings
from voice_learner.ports.model import Model, ModelError, Usage

INSTALL = "the eval's packages are in its group: uv run --group eval python eval/run_prelude.py"


def claude(name: str) -> Model:
    """Claude, by model name, at the package's default effort for its default model."""
    return ClaudeModel(model=name, effort=DEFAULT_EFFORT if name == DEFAULT_MODEL else None)


def main(
    argv: list[str],
    *,
    model_for: Callable[[str], Model] = claude,
    voice_model: Callable[[Settings], Model] = ClaudeModel.from_settings,
    rows: Callable[[Source], Sequence[Row]] = hub.rows,
) -> int:
    """Run the benchmark as `argv` asks. Returns the exit code."""
    parser = argparse.ArgumentParser(description="Run PRELUDE's benchmark against an agent.")
    parser.add_argument("--task", choices=sorted(TASKS), required=True)
    parser.add_argument("--voice", type=Path, help="a voice folder to rewrite the answers in")
    parser.add_argument("--count", type=int, default=200, help="messages to draw (200)")
    parser.add_argument("--seed", type=int, default=0, help="the sample's seed (0)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="the cold answer's model")
    parser.add_argument("--user-model", default=DEFAULT_MODEL, help="the user's model")
    parser.add_argument("--out", type=Path, required=True, help="the JSON lines file to write")
    args = parser.parse_args(argv)

    out: Path = args.out
    task = TASKS[args.task]
    if out.exists():
        return _stop(f"{out} exists; a run doesn't write over an earlier one")
    try:
        cold = Cold(model_for(args.model))
        agent: Agent = cold
        if args.voice:
            voice = VoiceFolder(args.voice).load()
            agent = InVoice(cold, voice_model(voice.settings), voice)
        user = SimulatedUser(model_for(args.user_model), task)
        out.parent.mkdir(parents=True, exist_ok=True)
        file = out.open("x", encoding="utf-8")
    except (ModelError, ValueError, OSError) as error:
        return _stop(str(error))
    try:
        messages = sample(task, count=args.count, seed=args.seed, rows=rows)
    except (ValueError, OSError, zipfile.BadZipFile, ImportError) as error:
        file.close()
        out.unlink()
        return _stop(f"{error}; {INSTALL}" if isinstance(error, ImportError) else str(error))

    records: list[Record] = []
    with file:
        for record in run(task, messages, agent, user):
            file.write(record.to_json() + "\n")
            file.flush()
            records.append(record)
    summary = summarize(records)
    sys.stdout.write(describe(summary) + "\n")
    if len(records) < len(messages):
        return _stop(f"stopped after {STOP_AFTER} failures in a row")
    return 0 if summary.mean_cost is not None else 1


def describe(summary: Summary) -> str:
    """The summary in two lines."""
    mean = "no mean cost" if summary.mean_cost is None else f"mean cost {summary.mean_cost:.1f}"
    return (
        f"{summary.messages} messages, {summary.failed} failed, {summary.accepted} accepted as "
        f"written; {mean}\nwriter: {_tokens(summary.writer)}; user: {_tokens(summary.user)}"
    )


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
