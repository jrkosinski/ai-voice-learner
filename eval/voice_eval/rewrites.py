"""The two rewrites the evals measure: a text in a voice, and a text after samples of a writer.

Both ask what the package's `rewrite_in_place` asks. In a voice, it is `rewrite_in_place` itself,
cut pass and all, on a document in memory. After samples, the voice's place in the system prompt
goes to the latest texts the writer revised, which is the comparison the project's claim rests on:
that edits teach more than samples.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime

from voice_learner.adapters.workspace_memory import MemoryWorkspace
from voice_learner.core.voice import Voice
from voice_learner.core.writing import (
    WritingError,
    Written,
    rewrite_in_place,
    rewrite_prompt,
    tagged,
)
from voice_learner.ports.model import Completion, Model

DOCUMENT = "answer.md"

# PRELUDE's in-context baselines showed the model five past examples.
SAMPLES_KEPT = 5
SAMPLES = (
    "You write in one person's voice. Below are samples of the person's own writing, each about "
    "something else: they show the voice. Take from them how the person writes, never what the "
    "samples say, and leave out anything in them that isn't the writing itself, such as a line "
    "introducing it.\n\n{samples}\n"
)


def in_voice(text: str, *, voice: Voice, model: Model, now: datetime) -> Written:
    """The text rewritten in the voice, as the package rewrites a document in place."""
    workspace = MemoryWorkspace({DOCUMENT: text})
    return rewrite_in_place(DOCUMENT, voice=voice, model=model, workspace=workspace, now=now)


def samples_system(samples: Iterable[str]) -> str:
    """The system prompt that puts samples of the writer's own writing where a voice goes."""
    return SAMPLES.format(
        samples=tagged("samples", "\n".join(tagged("sample", text) for text in samples))
    )


def after_samples(text: str, *, samples: Iterable[str], model: Model) -> Completion:
    """The text rewritten after the samples; an empty answer is refused as a rewrite is."""
    completion = model.complete(system=samples_system(samples), prompt=rewrite_prompt(text))
    if not completion.text.strip():
        raise WritingError("the rewrite came back empty", usage=completion.usage)
    return completion
