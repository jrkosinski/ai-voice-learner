"""The README's example: one request drafted cold, and drafted in a voice, side by side.

The cold draft is the model's answer to the request as it stands, with the same closing line the
package's drafts ask for, and an empty system prompt. The draft in the voice is `draft_into`, the
package's own verb, cut pass and all, into a document in memory.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from voice_learner.adapters.workspace_memory import MemoryWorkspace
from voice_learner.core.voice import Voice
from voice_learner.core.writing import draft_into
from voice_learner.ports.model import Model, Usage

DOCUMENT = "example.md"
COLD = (
    "{request}\n\nReply with the text alone: no preamble, no notes on it, no code fence around it."
)


@dataclass(frozen=True, slots=True)
class Example:
    """The request, the two drafts, the model that wrote each, and what both took."""

    request: str
    cold: str
    cold_model: str
    in_voice: str
    voice_model: str
    usage: Usage


def example(
    request: str, *, voice: Voice, cold_model: Model, voice_model: Model, now: datetime
) -> Example:
    """Draft the request cold with one model and in the voice with the other."""
    if not request.strip():
        raise ValueError("an empty request asks for nothing")
    completion = cold_model.complete(system="", prompt=COLD.format(request=request.strip()))
    if not completion.text.strip():
        raise ValueError("the cold draft came back empty")
    written = draft_into(
        DOCUMENT, request, voice=voice, model=voice_model, workspace=MemoryWorkspace(), now=now
    )
    return Example(
        request.strip(),
        completion.text.strip(),
        completion.model,
        written.baseline.text.strip(),
        written.baseline.model,
        completion.usage + written.usage,
    )


def markdown(done: Example, *, voice: str, when: datetime) -> str:
    """The example as a Markdown page: the request quoted, then each draft under its heading."""
    quoted = "\n".join(f"> {line}".rstrip() for line in done.request.splitlines())
    return (
        "# One Request, Drafted Cold and in the Voice\n\n"
        f"Drafted {when.day} {when:%B %Y}: cold by `{done.cold_model}`, with an empty system "
        f"prompt, and in the voice at `{voice}` by `{done.voice_model}`, through the package's "
        "`draft_into`.\n\n"
        f"## The Request\n\n{quoted}\n\n"
        f"## Cold\n\n{done.cold}\n\n"
        f"## In the Voice\n\n{done.in_voice}\n"
    )
