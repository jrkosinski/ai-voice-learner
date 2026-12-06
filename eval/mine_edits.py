"""Mine a repo's history into a private eval set of a writer's edits.

    uv run python eval/mine_edits.py --repo ../work-notes \
        --patterns Branding/Voices/default/EditPatterns.md --exclude INDEX.md --exclude LEDGER.md

The set is two pair files in the package's format, `train.jsonl` (edits from the history) and
`test.jsonl` (the curated pairs, held out), and `report.md`, the counts with examples to spot-check.
It goes in `--out`, by default the user's data folder:

    ~/.local/share/ai-voice-learner/evals/past-edits/

and never inside a git repo, the one being mined or any other. Each run writes the set afresh, from
what it found.

The miner won't run without a list of terms to keep out (`--kept-out`, by default the file the
example voice's test reads, `~/.config/ai-voice-learner/kept-out.txt`) with a term in it: a pair
whose edit touches one is dropped, and every other mention is swapped for a placeholder. Only
counts are printed.
"""

from __future__ import annotations

import argparse
import os
import random
import secrets
import sys
from collections.abc import Callable
from pathlib import Path

from voice_eval.mining.git import inside_work_tree
from voice_eval.mining.mine import Mined, mine
from voice_eval.mining.sanitize import terms
from voice_learner.adapters.pair_file import JsonlPairLog

EXAMPLES = 10


def default_out() -> Path:
    """The user's data folder, as XDG has it, for the set."""
    root = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(root) / "ai-voice-learner" / "evals" / "past-edits"


def default_kept_out() -> Path:
    """The kept-out list the example voice's test reads."""
    default = Path.home() / ".config" / "ai-voice-learner" / "kept-out.txt"
    return Path(os.environ.get("VOICE_LEARNER_KEPT_OUT") or default)


def main(argv: list[str]) -> int:
    """Mine as `argv` asks. Returns the exit code."""
    parser = argparse.ArgumentParser(description="Mine a writer's edits from a repo's history.")
    parser.add_argument("--repo", type=Path, required=True, help="the git repo to mine")
    parser.add_argument("--patterns", help="the repo's edit patterns file, for the test set")
    parser.add_argument("--exclude", action="append", default=[], help="a path pattern to skip")
    parser.add_argument("--kept-out", type=Path, default=default_kept_out(), help="terms to drop")
    parser.add_argument("--out", type=Path, default=default_out(), help="where the set goes")
    args = parser.parse_args(argv)

    kept_out: Path = args.kept_out
    out: Path = args.out
    repo: Path = args.repo
    if not kept_out.is_file():
        return _stop(f"no list of kept out terms at {kept_out}; the miner won't run without one")
    kept = terms(kept_out.read_text(encoding="utf-8-sig"))
    if not kept:
        return _stop(f"{kept_out} has no terms in it; the miner won't run without one")
    if inside_work_tree(out):
        return _stop(f"{out} is inside a git repo; the set stays outside every repo")
    try:
        mined = mine(repo, patterns=args.patterns, exclude=args.exclude, terms=kept)
    except ValueError as error:
        return _stop(str(error))
    out.mkdir(parents=True, exist_ok=True)
    _replace(out / "train.jsonl", lambda path: JsonlPairLog(path).append(mined.train))
    _replace(out / "test.jsonl", lambda path: JsonlPairLog(path).append(mined.test))
    _replace(out / "report.md", lambda path: path.write_text(report(mined), encoding="utf-8"))
    sys.stdout.write(
        f"{len(mined.train)} training pairs, {len(mined.test)} test pairs, in {out}; "
        f"report.md there has the counts and examples\n"
    )
    return 0


def report(mined: Mined) -> str:
    """The counts, and examples of the training pairs to spot-check."""
    counts = mined.report
    rows = [
        ("Markdown files", counts.files),
        ("Steps from one version to the next", counts.steps),
        ("Skipped, the model's own commits", counts.by_claude),
        ("Skipped, merges", counts.merges),
        ("Kept, swaps and cuts", counts.kept),
        ("Dropped, paragraphs added", counts.added),
        ("Dropped, paragraphs cut whole", counts.cut),
        ("Dropped, paragraphs moved", counts.moved),
        ("Dropped, paragraphs rewritten", counts.rewritten),
        ("Dropped, paragraphs grown", counts.grown),
        ("Dropped, facts changed (numbers, names, code, links, boxes)", counts.content),
        ("Dropped, a kept-out term in the edit", counts.dropped_for_mentions),
        ("Left out of training, holding a test pair", counts.overlapping_test),
        ("Curated pairs read", counts.curated),
        ("Training pairs", len(mined.train)),
        ("Test pairs", len(mined.test)),
    ]
    table = "\n".join(f"| {name} | {value} |" for name, value in rows)
    picked = random.Random(0).sample(mined.train, min(EXAMPLES, len(mined.train)))
    examples = "\n\n".join(
        f"**Before:** {pair.before}\n\n**After:** {pair.after}" for pair in picked
    )
    return f"# Mined Edits\n\n| | |\n|---|---|\n{table}\n\n## Examples\n\n{examples}\n"


def _replace(target: Path, write: Callable[[Path], object]) -> None:
    """Write a file whole: into a fresh temporary file beside it, then renamed to it."""
    temporary = target.with_name(f".{target.name}.{secrets.token_hex(4)}.part")
    try:
        write(temporary)
        temporary.touch()
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def _stop(message: str) -> int:
    sys.stderr.write(f"{message}\n")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
