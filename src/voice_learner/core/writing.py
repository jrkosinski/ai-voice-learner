"""Writing in a voice: drafting a document from a request, and rewriting one in place.

Both ask the model under one system prompt per voice, built the same way every time and cached
on the model's side: the rules, the essence and the illustrative pairs, with the system's `voice`
blocks taken out, since they're data for the code, not guidance for the writer. What the model
wrote goes into the document, and a baseline of it is kept for learning to diff the person's edits
against.

Writing refuses to lose anything the person wrote. Everything that can be checked is checked before
the model is asked: the document's path, that it can be written, the time. Drafting over a
document that exists, or over a document's baseline, needs `replace`. The document is written only
if it still holds what was read before the call; an edit the person saved meanwhile wins. A rewrite
keeps the person's original in its baseline, and their line endings in the text.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from voice_learner.core.baselines import Baseline, BaselineFormatError, Kind
from voice_learner.core.voice import Voice
from voice_learner.ports.model import Completion, Model, Usage
from voice_learner.ports.workspace import Workspace

INTRODUCTION = (
    "You write in one person's voice. The rules, the essence and the examples below were learned "
    "from the edits that person made to drafts like yours: they are how the person writes. Follow "
    "the rules. Where none of them covers a choice, write the way the essence and the examples "
    "suggest."
)

DRAFT = """\
Write the following, in the voice.

{request}

Reply with the text alone: no preamble, no notes on it, no code fence around it."""

REWRITE = """\
Rewrite the text below in the voice. Keep everything it says: its facts, numbers, names, links \
and quotations, the order of its points, and its Markdown structure. Change only how it's said.

{text}

Reply with the rewritten text alone: no preamble, no notes on it, no code fence around it."""


class WritingError(Exception):
    """Writing that was refused, and why; nothing was written."""


@dataclass(frozen=True, slots=True)
class Written:
    """What went into a document, and what the model used to write it."""

    baseline: Baseline
    usage: Usage


def system_prompt(voice: Voice) -> str:
    """The voice as the model reads it; empty for a voice with nothing in it yet."""
    parts = [
        (tag, text.strip())
        for tag, text in (
            ("rules", voice.rules.without_blocks()),
            ("essence", voice.essence.without_blocks()),
            ("examples", voice.examples),
        )
        if text.strip()
    ]
    if not parts:
        return ""
    sections = "\n\n".join(_tagged(tag, text) for tag, text in parts)
    return f"{INTRODUCTION}\n\n{sections}\n"


def draft_into(
    document: str,
    request: str,
    *,
    voice: Voice,
    model: Model,
    workspace: Workspace,
    now: datetime,
    replace: bool = False,
) -> Written:
    """Draft a new document from a request, in the voice, and keep its baseline."""
    if not request.strip():
        raise WritingError("an empty request asks for nothing")
    _check_time(now)
    workspace.check(document)
    expected = workspace.read(document) if workspace.exists(document) else None
    if not replace:
        if expected is not None:
            raise WritingError(f"{document} exists; drafting into it would lose what's there")
        _refuse_baseline(workspace, document)
    prompt = DRAFT.format(request=_tagged("request", request.strip()))
    completion = model.complete(system=system_prompt(voice), prompt=prompt)
    baseline = _baseline(Kind.DRAFT, request, completion, voice, now, line_end="\n")
    workspace.keep(document, baseline, expected=expected, replace=replace)
    return Written(baseline=baseline, usage=completion.usage)


def rewrite_in_place(
    document: str,
    *,
    voice: Voice,
    model: Model,
    workspace: Workspace,
    now: datetime,
    replace: bool = False,
) -> Written:
    """Rewrite a document in the voice, keeping the person's original in its baseline."""
    _check_time(now)
    workspace.check(document)
    original = workspace.read(document)
    if not original.strip():
        raise WritingError(f"{document} has nothing to rewrite")
    if not replace:
        _refuse_baseline(workspace, document)
    prompt = REWRITE.format(text=_tagged("text", original.strip()))
    completion = model.complete(system=system_prompt(voice), prompt=prompt)
    line_end = "\r\n" if "\r\n" in original else "\n"
    baseline = _baseline(Kind.REWRITE, original, completion, voice, now, line_end=line_end)
    workspace.keep(document, baseline, expected=original, replace=replace)
    return Written(baseline=baseline, usage=completion.usage)


def _tagged(tag: str, text: str) -> str:
    """Wrap text in a tag whose closing form the text doesn't contain."""
    name, number = tag, 1
    while f"</{name}>" in text or f"<{name}>" in text:
        number += 1
        name = f"{tag}-{number}"
    return f"<{name}>\n{text}\n</{name}>"


def _check_time(now: datetime) -> None:
    if now.utcoffset() is None:
        raise WritingError("the time needs a time zone")


def _refuse_baseline(workspace: Workspace, document: str) -> None:
    try:
        earlier = workspace.baseline(document)
    except BaselineFormatError as error:
        raise WritingError(f"{document}'s baseline can't be read: {error}") from error
    if earlier is not None:
        raise WritingError(
            f"{document} has a baseline already, from {earlier.created_at:%Y-%m-%d %H:%M} UTC; "
            "pass replace to write over it"
        )


def _baseline(
    kind: Kind, source: str, completion: Completion, voice: Voice, now: datetime, *, line_end: str
) -> Baseline:
    text = completion.text.strip().replace("\r\n", "\n").replace("\n", line_end) + line_end
    return Baseline(
        kind=kind,
        voice=voice.settings.name,
        model=completion.model,
        created_at=now,
        source=source,
        text=text,
    )
