r"""Draft one request cold and in a voice, for the README's example.

    uv run python eval/draft_example.py --voice examples/voices/default --out docs/example.md \\
        --request "Write a short proposal to the team, around 150 words, to replace the Monday \\
    status meeting with a written update that everyone posts by 10am. Make the case, and say \\
    what changes for people from next week."

The cold draft comes from `--model` (Claude Opus 5.5 unless named) with an empty system prompt; the
draft in the voice from the model the voice's settings name, through `draft_into`, cut pass and
all. Both go into `--out` as Markdown with the request and the models. The models run on the
subscription through Claude Code, or on an API key with `--backend api`. Exits 1 when the voice
can't be read, a model fails, or the file can't be written; nothing is written then.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from voice_eval.backends import BACKENDS, DEFAULT_BACKEND
from voice_eval.example import example, markdown
from voice_learner.adapters.claude import DEFAULT_MODEL
from voice_learner.adapters.voice_folder import VoiceFolder
from voice_learner.core.documents import VoiceFormatError
from voice_learner.core.voice import Settings
from voice_learner.core.writing import WritingError
from voice_learner.ports.model import Model, ModelError


def main(
    argv: list[str],
    *,
    cold_model: Callable[[str], Model] | None = None,
    voice_model: Callable[[Settings], Model] | None = None,
) -> int:
    """Draft as `argv` asks. Returns the exit code."""
    parser = argparse.ArgumentParser(description="Draft one request cold and in a voice.")
    parser.add_argument("--voice", type=Path, required=True, help="the voice folder")
    request = parser.add_mutually_exclusive_group(required=True)
    request.add_argument("--request", help="what to write")
    request.add_argument("--request-file", type=Path, help="a file holding what to write")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="the cold draft's model")
    parser.add_argument(
        "--backend",
        choices=sorted(BACKENDS),
        default=DEFAULT_BACKEND,
        help="Claude through Claude Code on the subscription, or on an API key (subscription)",
    )
    parser.add_argument("--out", type=Path, default=Path("docs/example.md"), help="where it goes")
    args = parser.parse_args(argv)
    backend = BACKENDS[args.backend]
    cold_model = cold_model or backend.by_name
    voice_model = voice_model or backend.for_voice

    now = datetime.now(UTC)
    try:
        asked = (
            args.request_file.read_text(encoding="utf-8")
            if args.request_file is not None
            else args.request
        )
        voice = VoiceFolder(args.voice).load()
        done = example(
            asked,
            voice=voice,
            cold_model=cold_model(args.model),
            voice_model=voice_model(voice.settings),
            now=now,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(markdown(done, voice=str(args.voice), when=now), encoding="utf-8")
    except (VoiceFormatError, ModelError, WritingError, ValueError, OSError) as error:
        sys.stderr.write(f"{error}\n")
        return 1
    usage = done.usage
    sys.stdout.write(
        f"written to {args.out}; {usage.input_tokens} tokens in, {usage.output_tokens} out\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
