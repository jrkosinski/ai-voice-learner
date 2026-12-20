"""The MCP server: the verbs as tools over stdio, for Claude Code or any other MCP client.

The server is a thin adapter over the core. Each tool takes plain arguments, calls the core with
the active voice, the workspace and the model the server was started with, and returns a report
the client reads as text or as structured data. The verbs are the plan's: `draft`, `rewrite`,
`check`, `learn` and `voice`; `answer` takes the person's answer to a question the learner asked,
and `consolidate` graduates candidates when the voice's graduation is manual.

The server is started with one or more voice folders, the first of them active, and `voice`
switches between them by name. The workspace is a folder: documents are named by their path
inside it, and nothing outside it is read or written. The model is Claude through Claude Code on
the person's own login (`--backend claude-code`, the default) or through the API (`--backend
api`), built from the active voice's settings when a call first asks it, so a voice that names
another model gets it, and a call that never asks the model never builds one. The voice is read
on every call, never cached: its files are the person's to edit.

A refusal from the core (a document that exists, a bad tag, a model that's down, a voice folder
that can't be read) comes back as the tool's error, in the core's words. A refusal before anything
is written writes nothing; one after a partial write names what was saved, as the core's messages
do. Anything else that goes wrong is the SDK's to report. The SDK runs each tool on a worker
thread, and stdout is the protocol's: nothing here prints.

`main` is the `voice-learner-mcp` console script. The `mcp` SDK is an optional extra of the package
(`ai-voice-learner[mcp]`), so a library user doesn't install a web stack they won't use.
"""

from __future__ import annotations

import argparse
import functools
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

try:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
except ModuleNotFoundError as missing:
    raise ModuleNotFoundError(
        "the MCP server needs the package's mcp extra: pip install 'ai-voice-learner[mcp]'",
        name=missing.name,
    ) from missing

import voice_learner
from voice_learner.adapters.claude import ClaudeModel
from voice_learner.adapters.claude_code import ClaudeCodeModel
from voice_learner.adapters.voice_folder import VoiceFolder
from voice_learner.adapters.workspace_folder import FolderWorkspace
from voice_learner.core import checks, learning, writing
from voice_learner.core.documents import Evidence, VoiceFormatError
from voice_learner.core.graduation import Graduation
from voice_learner.core.pairs import Reason
from voice_learner.core.preferences import Preference
from voice_learner.core.questions import Answer, Question
from voice_learner.core.swaps import Candidate
from voice_learner.core.voice import Settings, Voice
from voice_learner.ports.model import Completion, Model, ModelError, ModelRejectedError, Usage
from voice_learner.ports.voices import VoiceStore
from voice_learner.ports.workspace import Workspace

NAME = "voice-learner"
INSTRUCTIONS = (
    "Voice Learner writes in one person's voice, learned from the edits they make to drafts. "
    "`draft` writes a new document from a request and `rewrite` puts an existing one into the "
    "voice; both keep a baseline of what was written, so the person's edits can be learned from "
    "later with `learn`. `check` finds where a text breaks the voice's rules without changing it. "
    "`voice` shows the voice's layers and the questions waiting for the person's answer, which "
    "`answer` takes; `consolidate` turns the phrases the person keeps taking out, and the "
    "preferences their edits keep showing, into rules. "
    "Documents are named by their path inside the workspace."
)
BACKENDS: dict[str, Callable[[Settings], Model]] = {
    "claude-code": ClaudeCodeModel.from_settings,
    "api": ClaudeModel.from_settings,
}
# What the core refuses with a reason the client should read; anything else is a fault.
REFUSED = (writing.WritingError, learning.LearningError, ModelError, ValueError, OSError)


@dataclass
class _Lazy:
    """A model built on its first call, so a call that never asks the model never builds one.

    What goes wrong building it (no Claude Code, a voice that can't be read) is a `ModelError`,
    as the port has them, raised where the model was asked.
    """

    build: Callable[[], Model]
    built: Model | None = None

    def complete(self, *, system: str, prompt: str) -> Completion:
        """Build the model if this is the first call, then ask it."""
        if self.built is None:
            try:
                self.built = self.build()
            except (ValueError, OSError) as error:
                raise ModelRejectedError(f"the model can't be built: {error}") from error
        return self.built.complete(system=system, prompt=prompt)


@dataclass
class Serving:
    """What the server works with: the voices by name, which is active, the workspace, the model.

    `model` builds the model from the active voice's settings on each call. `now` is the clock.
    """

    voices: dict[str, VoiceStore]
    active: str
    workspace: Workspace
    model: Callable[[Settings], Model]
    now: Callable[[], datetime] = field(default=lambda: datetime.now(UTC))


# The reports the tools return: plain data, shaped for a client to read.


@dataclass(frozen=True)
class Place:
    """One place a text breaks a rule: the rule, the line, what was found, what to say instead."""

    rule: str
    line: int
    found: str
    reason: str
    alternatives: tuple[str, ...]


@dataclass(frozen=True)
class WriteReport:
    """What a draft or a rewrite wrote, and what it took.

    `cut` says whether the cut pass's edit went in: None when it didn't run. `findings` are what the
    checks still find in the text written.
    """

    document: str
    voice: str
    model: str
    cut: bool | None
    findings: tuple[Place, ...]
    usage: Usage


@dataclass(frozen=True)
class CheckReport:
    """Where a text breaks the voice's rules."""

    voice: str
    findings: tuple[Place, ...]


@dataclass(frozen=True)
class Asked:
    """A question the learner asked: its id, what it asks, and the rule it's about, if one."""

    id: str
    text: str
    rule: str | None


@dataclass(frozen=True)
class Phrase:
    """A phrase the voice could ban, or has: how many learns took it out, and what replaced it.

    With `preference`, it's the title of a preference, and `taken_out` how many learns showed it;
    `conflict` is the rule of the voice it was vetoed for contradicting, which the person may want
    to change or take out.
    """

    phrase: str
    taken_out: int
    alternatives: tuple[str, ...]
    rule: str | None
    preference: bool = False
    conflict: str | None = None


@dataclass(frozen=True)
class PreferenceView:
    """A preference the edits given no reason show: what it says, and in how many learns.

    `against` is how many learns went against it.
    """

    title: str
    rule: str
    shown: int
    against: int


@dataclass(frozen=True)
class ConsolidateReport:
    """What a consolidation did: graduated, vetoed, found taken out, skipped, and what's open.

    `pinned` names the rules the person edited since the system last saved them, pinned now, and
    `pinned_claims` the claims of the essence. `preferences` are those shown often enough to become
    rules, and `unread` how many edits given no reason wait for a learn to read them.
    """

    graduated: tuple[Phrase, ...]
    vetoed: tuple[Phrase, ...]
    removed: tuple[Phrase, ...]
    skipped: dict[str, str]
    pinned: tuple[str, ...]
    pinned_claims: tuple[str, ...]
    uncounted: str | None
    judged: int
    waiting: int
    candidates: tuple[Phrase, ...]
    preferences: tuple[PreferenceView, ...]
    unread: int
    usage: Usage


@dataclass(frozen=True)
class LearnReport:
    """What a learn found and did.

    `pairs` is how many edits it found, and `added` how many the record didn't hold already.
    `read_as` is how the reason was taken, None with no reason. `rule` names a rule the reason
    stated. `questions` are the ones the edits wait on. `candidates` are the phrases taken out often
    enough to ban, and `removed` the graduates found taken out of the rules. `pinned` names the
    rules the person edited since the system last saved them, pinned now, and `pinned_claims` the
    claims of the essence. `unchecked` and `uncounted` say why the edits weren't checked against the
    rules or the evidence counted, when they couldn't be. `judged` is how many edits and paragraphs
    the model judged against the rules code can't check, and `waiting` how many still wait.
    `inferred` are the preferences the model read in edits given no reason this time, with their
    counts, `preferences` those shown often enough to become rules, and `unread` how many edits
    still wait to be read.
    `consolidated` is what the consolidation after the learn did, with the voice's graduation
    automatic.
    """

    pairs: int
    added: int
    read_as: str | None
    rule: str | None
    rule_added: bool
    questions: tuple[Asked, ...]
    candidates: tuple[Phrase, ...]
    removed: tuple[Phrase, ...]
    pinned: tuple[str, ...]
    pinned_claims: tuple[str, ...]
    unchecked: str | None
    uncounted: str | None
    judged: int
    waiting: int
    inferred: tuple[PreferenceView, ...]
    preferences: tuple[PreferenceView, ...]
    unread: int
    consolidated: ConsolidateReport | None
    unconsolidated: str | None
    usage: Usage


@dataclass(frozen=True)
class AnswerReport:
    """An answer as kept: the question it answers, how the model read it, and the rule it touched.

    `read_as` is None when the model didn't read the answer: tags alone, or no model. `judged` and
    `waiting` are the edits and paragraphs the model judged in the recount, and those still waiting.
    `pinned` names the rules the person edited since the system last saved them, pinned now, and
    `pinned_claims` the claims of the essence. `inferred`, `preferences` and `unread` are as a
    learn has them.
    """

    question: str
    read_as: str | None
    rule: str | None
    rule_added: bool
    candidates: tuple[Phrase, ...]
    removed: tuple[Phrase, ...]
    pinned: tuple[str, ...]
    pinned_claims: tuple[str, ...]
    uncounted: str | None
    judged: int
    waiting: int
    inferred: tuple[PreferenceView, ...]
    preferences: tuple[PreferenceView, ...]
    unread: int
    usage: Usage


@dataclass(frozen=True)
class RuleView:
    """One rule as the voice shows it: its title, whether pinned, what it bans, its evidence."""

    title: str
    pinned: bool
    banned: int
    evidence: Evidence


@dataclass(frozen=True)
class ClaimView:
    """One claim of the essence: its title, and whether the person pinned it."""

    title: str
    pinned: bool


@dataclass(frozen=True)
class VoiceReport:
    """The active voice, layer by layer, and the questions waiting for an answer.

    `voices` names every voice the server has. `pairs` is how many edits the record holds (layer
    1), `rules` the rules (layer 2) and `essence` the claims (layer 3); `examples` says whether the
    voice has illustrative pairs. `preferences` are those the edits given no reason have shown, with
    their counts, rules now or not, and `uncounted` why they aren't listed, when their record can't
    be read.
    """

    name: str
    voices: tuple[str, ...]
    settings: Settings
    rules: tuple[RuleView, ...]
    essence: tuple[ClaimView, ...]
    examples: bool
    pairs: int
    questions: tuple[Asked, ...]
    preferences: tuple[PreferenceView, ...]
    uncounted: str | None


def _places(findings: Iterable[checks.Finding]) -> tuple[Place, ...]:
    return tuple(Place(f.rule, f.line, f.found, f.reason, f.alternatives) for f in findings)


def _phrases(candidates: Iterable[Candidate]) -> tuple[Phrase, ...]:
    return tuple(
        Phrase(c.phrase, c.taken_out, tuple(word for word, _ in c.swapped_for), c.rule)
        for c in candidates
    )


def _graduates(records: Iterable[Graduation]) -> tuple[Phrase, ...]:
    return tuple(
        Phrase(g.phrase, g.taken_out, g.alternatives, g.rule, g.preference, g.conflict)
        for g in records
    )


def _preferences(preferences: Iterable[Preference]) -> tuple[PreferenceView, ...]:
    return tuple(PreferenceView(p.title, p.rule, p.shown, p.against) for p in preferences)


def _asked(questions: Iterable[Question]) -> tuple[Asked, ...]:
    return tuple(Asked(q.id, q.text, q.rule) for q in questions)


def _written(document: str, written: writing.Written) -> WriteReport:
    return WriteReport(
        document,
        written.baseline.voice,
        written.baseline.model,
        written.cut,
        _places(written.findings),
        written.usage,
    )


def _consolidated(done: learning.Consolidated) -> ConsolidateReport:
    return ConsolidateReport(
        _graduates(done.graduated),
        _graduates(done.vetoed),
        _graduates(done.removed),
        dict(done.skipped),
        done.pinned,
        done.pinned_claims,
        done.uncounted,
        done.judged,
        done.waiting,
        _phrases(done.candidates),
        _preferences(done.preferences),
        done.unread,
        done.usage,
    )


def _learned(learned: learning.Learned) -> LearnReport:
    return LearnReport(
        len(learned.pairs),
        learned.added,
        learned.read_as.value if learned.read_as is not None else None,
        learned.rule,
        learned.rule_added,
        _asked(learned.questions),
        _phrases(learned.candidates),
        _graduates(learned.removed),
        learned.pinned,
        learned.pinned_claims,
        learned.unchecked,
        learned.uncounted,
        learned.judged,
        learned.waiting,
        _preferences(learned.inferred),
        _preferences(learned.preferences),
        learned.unread,
        _consolidated(learned.consolidated) if learned.consolidated is not None else None,
        learned.unconsolidated,
        learned.usage,
    )


def _reason(text: str | None, tags: Sequence[str] | None) -> Reason | None:
    """The reason as given, or None when none was; a bad tag is a `ValueError`."""
    if text is None and not tags:
        return None
    return Reason(text=text, tags=frozenset(tags or ()))


def _refusing[**P, R](tool: Callable[P, R]) -> Callable[P, R]:
    """Turn what the core refuses into the tool's error, with the core's words."""

    @functools.wraps(tool)
    def refusing(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return tool(*args, **kwargs)
        except REFUSED as error:
            raise ToolError(str(error)) from error

    return refusing


def build(serving: Serving) -> MCPServer:
    """The server, with the verbs as its tools, over what it's given to serve."""
    server = MCPServer(NAME, instructions=INSTRUCTIONS, version=voice_learner.__version__)

    def store() -> VoiceStore:
        return serving.voices[serving.active]

    def model_for(voice: Voice) -> Model:
        return serving.model(voice.settings)

    def model_later(kept: VoiceStore) -> Model:
        """The model for a call that may never ask it, built from the voice when it's asked."""
        return _Lazy(lambda: serving.model(kept.load().settings))

    @server.tool()
    @_refusing
    def draft(document: str, request: str, replace: bool = False) -> WriteReport:
        """Draft a new document from a request, in the voice, and keep its baseline.

        `document` is the path to write, inside the workspace. Give the request every fact the
        document should hold; the model writes placeholders for what it isn't told. Drafting over a
        document that exists, or over one with a baseline, needs `replace`. The report says what the
        checks still find in the text written.
        """
        voice = store().load()
        written = writing.draft_into(
            document,
            request,
            voice=voice,
            model=model_for(voice),
            workspace=serving.workspace,
            now=serving.now(),
            replace=replace,
        )
        return _written(document, written)

    @server.tool()
    @_refusing
    def rewrite(document: str, replace: bool = False) -> WriteReport:
        """Rewrite a document in the voice, in place, keeping the original in its baseline.

        `document` is the path inside the workspace. Everything it says is kept; only how it's said
        changes. A document with a baseline already needs `replace`.
        """
        voice = store().load()
        written = writing.rewrite_in_place(
            document,
            voice=voice,
            model=model_for(voice),
            workspace=serving.workspace,
            now=serving.now(),
            replace=replace,
        )
        return _written(document, written)

    @server.tool()
    @_refusing
    def check(text: str | None = None, document: str | None = None) -> CheckReport:
        """Find where a text breaks the voice's rules, without changing anything.

        Give the text itself, or the path of a document inside the workspace, one of them. No
        model is called: only the rules code can check are found, the words and patterns the voice
        bans, each with what the voice says instead.
        """
        if text is None:
            if document is None:
                raise ValueError("give the text or a document, one of them")
            text = serving.workspace.read(document)
        elif document is not None:
            raise ValueError("give the text or a document, one of them")
        voice = store().load()
        return CheckReport(voice.settings.name, _places(checks.check(voice, text)))

    @server.tool()
    @_refusing
    def learn(
        document: str,
        reason: str | None = None,
        tags: list[str] | None = None,
        before: str | None = None,
    ) -> LearnReport:
        """Record what the person's edits to a document teach, and move its baseline on.

        Without `before`, the edits are those made since the server wrote the document. With
        `before`, the path inside the workspace of an earlier version, the edits are from that
        version to the document, made anywhere. A reason says why, in words, as tags, or both; the
        tags `this-once` and `fact` mark a one-off that teaches nothing. Without a reason, the model
        reads the edits for the preferences they show. With the voice's graduation
        automatic, the learn consolidates after recording.
        """
        kept = store()
        given = _reason(reason, tags)
        model = model_later(kept)
        now = serving.now()
        if before is None:
            learned = learning.learn_from_file(
                document,
                workspace=serving.workspace,
                store=kept,
                now=now,
                reason=given,
                model=model,
            )
        else:
            earlier, later = serving.workspace.read(before), serving.workspace.read(document)
            learned = learning.learn_from_texts(
                earlier,
                later,
                store=kept,
                now=now,
                context={"before": before, "after": document},
                reason=given,
                model=model,
            )
        return _learned(learned)

    @server.tool()
    @_refusing
    def answer(
        question: str, reason: str | None = None, tags: list[str] | None = None
    ) -> AnswerReport:
        """Answer one of the voice's open questions, by its id, with a reason as `learn` takes one.

        `voice` lists the open questions. An answer that says the rule is wrong counts against it;
        `this-once` says the edit was a one-off.
        """
        given = _reason(reason, tags)
        if given is None:
            raise ValueError("an answer needs a reason: words, tags or both")
        kept = store()
        answered = learning.answer_question(
            question, given, store=kept, now=serving.now(), model=model_later(kept)
        )
        return AnswerReport(
            answered.answer.question,
            answered.answer.read_as.value if answered.answer.read_as is not None else None,
            answered.rule,
            answered.rule_added,
            _phrases(answered.candidates),
            _graduates(answered.removed),
            answered.pinned,
            answered.pinned_claims,
            answered.uncounted,
            answered.judged,
            answered.waiting,
            _preferences(answered.inferred),
            _preferences(answered.preferences),
            answered.unread,
            answered.usage,
        )

    @server.tool()
    @_refusing
    def consolidate() -> ConsolidateReport:
        """Graduate what the person keeps doing to drafts into the voice's rules.

        That's the phrases they keep taking out, and the preferences their edits with no reason keep
        showing. Each candidate goes through the replay gate first, which rewrites past edits with
        the rule and vetoes a rule that moves them further from what the person wrote. Needed when
        the voice's graduation is manual; with it automatic, every learn does this.
        """
        kept = store()
        done = learning.consolidate(kept, now=serving.now(), model=model_later(kept))
        return _consolidated(done)

    @server.tool()
    @_refusing
    def voice(name: str | None = None) -> VoiceReport:
        """Show the active voice, layer by layer, with the questions waiting for an answer.

        With `name`, switch to that voice first; every tool then works in it. Switch in a call of
        its own: a tool called in the same batch may run before or after the switch. The report
        names every voice the server has.
        """
        if name is not None and name not in serving.voices:
            voices = ", ".join(sorted(serving.voices))
            raise ValueError(f"no voice named {name!r}; the voices are {voices}")
        kept = serving.voices[name] if name is not None else store()
        loaded = kept.load()
        if name is not None:
            serving.active = name
        entries = kept.questions.read()
        answered = {entry.question for entry in entries if isinstance(entry, Answer)}
        waiting = [e for e in entries if isinstance(e, Question) and e.id not in answered]
        shown: list[Preference] = []
        uncounted = None
        try:
            shown = learning.preferences_on_record(kept)
        except learning.LearningError as error:
            uncounted = str(error)
        return VoiceReport(
            loaded.settings.name if name is None else name,
            tuple(serving.voices),
            loaded.settings,
            tuple(
                RuleView(s.title, s.data.pinned is True, len(s.data.banned), s.data.evidence)
                for s in loaded.rules.sections
            ),
            tuple(ClaimView(s.title, s.data.pinned is True) for s in loaded.essence.sections),
            bool(loaded.examples.strip()),
            len(kept.pairs.read()),
            _asked(waiting),
            _preferences(shown),
            uncounted,
        )

    return server


def parse(argv: Sequence[str] | None = None) -> Serving:
    """What the command line asks the server to serve; a folder it can't serve ends the program."""
    parser = argparse.ArgumentParser(
        prog="voice-learner-mcp",
        description="Serve a voice's verbs as MCP tools over stdio, for Claude Code.",
    )
    parser.add_argument(
        "--voice",
        action="append",
        required=True,
        type=Path,
        metavar="FOLDER",
        help="a voice folder; repeat for more. The first is active, and `voice` switches",
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path(),
        metavar="FOLDER",
        help="the folder documents are named inside (default: the current folder)",
    )
    parser.add_argument(
        "--backend",
        choices=sorted(BACKENDS),
        default="claude-code",
        help="Claude through Claude Code on your login, or through the API (default: claude-code)",
    )
    args = parser.parse_args(argv)
    voices: dict[str, VoiceStore] = {}
    paths: dict[str, Path] = {}
    for folder in args.voice:
        store = VoiceFolder(folder)
        try:
            name = store.load().settings.name
        except VoiceFormatError as error:
            parser.error(f"{folder}: {error}")
        if name in voices:
            parser.error(f"two voices named {name!r}: {paths[name]} and {folder}")
        voices[name], paths[name] = store, folder
    if not args.workspace.is_dir():
        parser.error(f"{args.workspace}: not a folder")
    return Serving(
        voices, next(iter(voices)), FolderWorkspace(args.workspace), BACKENDS[args.backend]
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Serve over stdio until the client goes away: the `voice-learner-mcp` console script."""
    build(parse(argv)).run("stdio")
