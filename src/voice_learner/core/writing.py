"""Writing in a voice: drafting a document from a request, and rewriting one in place.

Both ask the model under one system prompt per voice, built the same way every time and cached
on the model's side: the rules, the essence and the illustrative pairs, with the system's `voice`
blocks taken out, since they're data for the code, not guidance for the writer. What the model
wrote goes into the document, and a baseline of it is kept for learning to diff the person's edits
against.

After the draft, unless the voice switches it off, a second pass only cuts: the model gets the
draft back with what the declared checks found in it and what the voice says instead, and the
loose patterns code can't find, and is told to cut, or make the smallest change that brings a
sentence within the rules, and add nothing. A rewrite's cut is also told to
keep every fact the person's text held. A cut that comes back more than a tenth longer than the
draft added something; one with fewer than half its words from the draft isn't an edit of it.
Either is thrown away, and so is a cut pass that fails: the draft goes in. A voice with no rules,
essence or examples has nothing to cut to, and skips the pass. What the checks find in the text
written comes back with it.

Writing refuses to lose anything the person wrote. Everything that can be checked is checked before
the model is asked: the document's path, that it can be written, the time. Drafting over a
document that exists, or over a document's baseline, needs `replace`. The document is written only
if it still holds what was read before the call; an edit the person saved meanwhile wins. A rewrite
keeps the person's original in its baseline, and their line endings in the text.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from difflib import SequenceMatcher

from voice_learner.core.baselines import Baseline, BaselineFormatError, Kind
from voice_learner.core.checks import Finding, check
from voice_learner.core.voice import Voice
from voice_learner.ports.model import Completion, Model, ModelError, Usage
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

CUT = """\
Below is a draft written in the voice. Edit it only by cutting, or by the smallest change that \
brings a sentence within the rules: a word swapped, a clause dropped. Add nothing: no new facts, \
sentences or points.{keep} If the draft breaks no rule, return it as it is.
{found}
{draft}

Reply with the edited text alone: no preamble, no notes on it, no code fence around it."""

KEEP = (
    " The draft rewrites a person's text: keep every fact, number, name, link and quotation in it, "
    "and cut only the wording."
)

# A cut longer than this, against the draft, added something; one with less than this share of
# its words from the draft isn't an edit of it. Either is thrown away.
CUT_LIMIT = 1.1
CUT_SIMILARITY = 0.5


class WritingError(Exception):
    """Writing that was refused, and why; nothing was written.

    `usage` is what the model had used when the refusal came: nothing, unless it came after a call.
    """

    def __init__(self, message: str, *, usage: Usage | None = None) -> None:
        super().__init__(message)
        self.usage = usage if usage is not None else Usage()


@dataclass(frozen=True, slots=True)
class Written:
    """What went into a document, and what writing it took.

    `cut` says whether the cut pass's edit went in: None when the pass didn't run, False when it
    failed or its edit was thrown away. `findings` are what the declared checks find in the text
    written.
    """

    baseline: Baseline
    usage: Usage
    cut: bool | None
    findings: tuple[Finding, ...]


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
    sections = "\n\n".join(tagged(tag, text) for tag, text in parts)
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
    prompt = DRAFT.format(request=tagged("request", request.strip()))
    return _write(
        workspace,
        document,
        kind=Kind.DRAFT,
        source=request,
        prompt=prompt,
        voice=voice,
        model=model,
        now=now,
        expected=expected,
        replace=replace,
        line_end="\n",
    )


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
    prompt = rewrite_prompt(original)
    return _write(
        workspace,
        document,
        kind=Kind.REWRITE,
        source=original,
        prompt=prompt,
        voice=voice,
        model=model,
        now=now,
        expected=original,
        replace=replace,
        line_end="\r\n" if "\r\n" in original else "\n",
    )


def _write(
    workspace: Workspace,
    document: str,
    *,
    kind: Kind,
    source: str,
    prompt: str,
    voice: Voice,
    model: Model,
    now: datetime,
    expected: str | None,
    replace: bool,
    line_end: str,
) -> Written:
    system = system_prompt(voice)
    written = model.complete(system=system, prompt=prompt)
    usage, cut = written.usage, None
    findings = check(voice, written.text.strip())
    if voice.settings.cut_pass and (system or findings):
        edit, cut_usage = _cut_pass(written.text.strip(), findings, voice, kind, model, system)
        usage += cut_usage
        cut = edit is not None
        written = edit if edit is not None else written
    baseline = _baseline(kind, source, written.text, written.model, voice, now, line_end=line_end)
    try:
        workspace.keep(document, baseline, expected=expected, replace=replace)
    except WritingError as error:
        raise WritingError(str(error), usage=usage) from error
    findings = check(voice, baseline.text)
    return Written(baseline=baseline, usage=usage, cut=cut, findings=tuple(findings))


def _cut_pass(
    draft: str, findings: list[Finding], voice: Voice, kind: Kind, model: Model, system: str
) -> tuple[Completion | None, Usage]:
    """Ask the model to cut the draft to the rules: its edit, or None to keep the draft.

    The prompt names what plain code found, with what the voice says instead, and the loose
    patterns code can't find, with their examples, for the model to look for.
    """
    found = ""
    if findings:
        lines = "\n".join(
            f"- line {finding.line}, rule {finding.rule!r}: found {_quoted((finding.found,))}, "
            f"{_line(finding.reason)}" + _instead(finding.alternatives)
            for finding in findings
        )
        found = (
            "\nPlain code found these, which the edit has to fix:\n\n"
            + tagged("found", lines)
            + "\n"
        )
    loose = [
        f"- rule {section.title!r}: {_line(entry.description or '')}, as in "
        f"{_quoted(entry.examples)}" + _instead(entry.alternatives)
        for section in voice.rules.sections
        for entry in section.data.banned
        if entry.kind == "loose"
    ]
    if loose:
        found += (
            "\nCode can't find these; look for them in the draft, and fix any there:\n\n"
            + tagged("look-for", "\n".join(loose))
            + "\n"
        )
    keep = KEEP if kind is Kind.REWRITE else ""
    prompt = CUT.format(keep=keep, found=found, draft=tagged("draft", draft))
    try:
        completion = model.complete(system=system, prompt=prompt)
    except ModelError as error:
        return None, error.usage
    if not _is_cut(draft, completion.text.strip()):
        return None, completion.usage
    return completion, completion.usage


def _quoted(texts: tuple[str, ...]) -> str:
    """Each text in double quotes, a quote or a line break inside one escaped."""
    return ", ".join(json.dumps(text, ensure_ascii=False) for text in texts)


def _line(text: str) -> str:
    """The text on one line."""
    return " ".join(text.split())


def _instead(alternatives: tuple[str, ...]) -> str:
    return f"; instead: {_quoted(alternatives)}" if alternatives else ""


def _is_cut(draft: str, edited: str) -> bool:
    """Whether the edit is a cut of the draft: not much longer, and made of the draft's words."""
    if not edited or len(edited) > len(draft) * CUT_LIMIT:
        return False
    before, after = re.findall(r"\w+", draft.lower()), re.findall(r"\w+", edited.lower())
    if not after:
        return not before
    matcher = SequenceMatcher(None, before, after, autojunk=False)
    kept = sum(block.size for block in matcher.get_matching_blocks())
    return kept >= len(after) * CUT_SIMILARITY


def rewrite_prompt(text: str) -> str:
    """What a rewrite asks the model, for the text given; the voice is in the system prompt."""
    return REWRITE.format(text=tagged("text", text.strip()))


def tagged(tag: str, text: str) -> str:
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
    kind: Kind,
    source: str,
    text: str,
    model: str,
    voice: Voice,
    now: datetime,
    *,
    line_end: str,
) -> Baseline:
    written = text.strip().replace("\r\n", "\n").replace("\n", line_end) + line_end
    return Baseline(
        kind=kind,
        voice=voice.settings.name,
        model=model,
        created_at=now,
        source=source,
        text=written,
    )
