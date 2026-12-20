# AI Voice Learner

Learns a writer's voice from the edits they make to machine drafts, then drafts in it.

A style prompt built from writing samples shows a model what a writer kept. An edit also shows what
they threw away: each time a person changes what the model wrote, the before and after mark where
the model's instinct was wrong. Voice Learner keeps those pairs, finds the patterns in them, and
turns the patterns that hold up into rules the next draft follows.

## The Numbers So Far

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/jrkosinski/ai-voice-learner/main/docs/past-edits-dark.svg">
  <img alt="Edit cost on 14 held-out pairs, mean tokens: 11.8 for the cold draft, 8.6 in the voice, 13.5 after samples" src="https://raw.githubusercontent.com/jrkosinski/ai-voice-learner/main/docs/past-edits-light.svg" width="640">
</picture>

The owner's own corrections, held out from the edits the voice was learned from: how many tokens
stand between what the model wrote and what the owner made of it, as the draft came, rewritten in
the voice, and rewritten after five samples of the owner's writing. The voice cost less than the
cold draft on nine pairs of fourteen; the samples cost more on eight. `eval/RESULTS.md` has every
number, dated, with its settings and its caveats, and CIPHER's published numbers beside them.

## An Example

One request, drafted by Claude Opus 5.5 cold, with an empty system prompt, and then in the example
voice, the owner's, through the package's `draft_into`; both as they came, on 12 December 2026
(`docs/example.md`).

> Write a short proposal to the team, around 150 words, to replace the Monday status meeting with a written update that everyone posts by 10am. Make the case, and say what changes for people from next week.

**Cold:**

> **Proposal: replace the Monday status meeting with a written update**
>
> I'd like us to drop the Monday status meeting and post written updates instead.
>
> Most of the meeting is each of us reporting in turn while everyone else listens. Little of it needs a live conversation, and anyone who is away misses it entirely. A written update takes a few minutes to write and less to read, and it leaves a record we can search later. It also gives us back an uninterrupted Monday morning.
>
> From next week:
>
> - The Monday meeting comes off the calendar.
> - Everyone posts an update in the team channel by 10am on Monday, covering what you finished last week, what you're working on this week, and anything blocking you.
> - Read the others' updates before noon, and reply in thread if you can help.
> - If something needs discussion, set up a short call with only the people involved.
>
> Let's try it for four weeks, then decide whether to keep it. If you have concerns, please tell me before Monday.

**In the voice:**

> # Replace the Monday Status Meeting With a Written Update
>
> I propose we drop the Monday status meeting and each post a written update by 10am instead.
>
> Most of the meeting is people taking turns reporting while everyone else waits. Reading the same updates takes a few minutes, and you can do it when it suits you. Anyone who's out on Monday can catch up later, and we'll have a record to search.
>
> We do lose the quick back-and-forth. When an update raises a question, reply to it; if it needs a conversation, set up a call with the people involved.
>
> From Monday, December 14:
>
> - The status meeting comes off the calendar
> - Everyone posts an update in the team channel by 10am
> - Each update covers what you finished last week, what you're doing this week and where you're stuck
> - Everyone reads the updates and replies where they can help
>
> I suggest we try it for a month, then decide whether to keep it. If you see a problem with this, tell me before Monday.

The voice's rules show where the two part: a Title Case heading, bullets with no end punctuation,
the loss named before the list, "where you're stuck" for "anything blocking you". On a request
this short the two drafts share most of their sentences; the rules are about what the model gets
wrong, and a plain note gives it little room to.

## Status

Nothing works end to end yet. Built so far: the tooling, CI and the release pipeline; the pair, the
record of one correction that everything else learns from; the voice folder the learner reads and
writes; the model; drafting and rewriting in a voice, as a library; the checks and the cut pass;
PRELUDE's benchmark, run against the rewrite; and learning's first steps, a person's edits recorded
as pairs and their reasons read: one-offs set aside, stated rules added, and questions asked where
an edit is unclear; the evidence for and against each rule, counted by code where it can check and
from the model's verdicts where it can't; and the words the person swaps and cuts, counted and
graduated into the rules behind a replay gate; the MCP server, the verbs as tools for Claude
Code; and the evals that measure the learner, on PRELUDE's users and on the owner's own past
edits. The rest of the learner comes in pull requests from here.

## Pairs

A pair is one correction: the text before, the text after, the channel it came through (a file
edit, a before and after, an edit to the voice's own rules or essence, and later an instruction, a
pick or a kept regenerate), when it was
recorded, the context it was made in, and the reason if one was given, in words, tags or both. Its
id is a hash of the correction, everything but the time: the same edit seen twice is one pair.

A voice keeps its pairs in `pairs.jsonl`, one JSON object a line, appended and never rewritten.
Each line has a format version, and reading one is strict: an unknown field, a newer version, or a
pair whose text no longer matches its id is refused, with the line's number. A write cut short is
skipped when reading and removed by the next append. `docs/decisions/0005` says why.

## Layout

The package is split to keep the logic testable without a model, a disk or a network:

- `voice_learner.core`: the logic, pure. Pairs in, the voice's layers out
- `voice_learner.ports`: what the core needs from the outside (the model, the voice store, the
  clock, etc...), declared as protocols
- `voice_learner.adapters`: the only code that touches files, the network or a model. It implements
  the ports, and turns each way of interacting into pairs

`tests/test_architecture.py` enforces the split by reading the source. The core and the ports may
import each other and a short list of standard library modules that do no I/O, and may not call the
builtins that do. `docs/decisions/` records why.

## Voices

A voice is a folder of files a person can read and edit:

- `WritingStyle.md`: the rules (layer 2), one `## ` section each
- `Essence.md`: the claims about what the voice is (layer 3), in the same form
- `EditPatterns.md`: a few before and after pairs that show how the rules sound
- `pairs.jsonl`: every pair (layer 1)
- `questions.jsonl`: the questions the learner asked about edits, and their answers
- `graduations.jsonl`: what became of each candidate to ban: graduated, vetoed, or taken out
- `judgments.jsonl`: the model's verdicts on the record's texts, for the rules code can't check
- `preferences.jsonl`: what the model said the edits given no reason show about how the person writes
- `samples/`: the person's own writing, Markdown (`.md`, `.markdown`) or text (`.txt`) files, if
  they supply any
- `voice.toml`: settings, a switch for each mechanism among them
- `.written/`: a copy of `WritingStyle.md` and `Essence.md` as the system last saved them

Every file is optional. The Markdown files are the source of truth, and the system writes into them
in two places only. One is a fenced `voice` block under a section, holding TOML with its data about
that rule or claim (pinned, what it bans, the evidence for and against). The other is a new rule at
the end of `WritingStyle.md`, when a reason states one or the edits have shown it often enough.
Saving rewrites that block in a fixed form, comments in it gone, and leaves every other byte alone,
and it refuses if the file changed since it was read; an edit a person made in the meantime wins. A
read-only file is left alone. `docs/decisions/0006` says why.

The person can edit the rules and the essence too, and the system tells their edits from its own
by the copy in `.written/`. Before it saves either document, each section that differs from the
copy is recorded in `pairs.jsonl` as an edit to the voice's own layers, whole, and each one edited
or added is pinned; a heading's number and the white space ending a line don't count. The learner
doesn't learn from those pairs. A pinned rule's bans are the person's: graduation gives them no new
alternatives. A pin the person takes off is written back as `pinned = false`, and an edit doesn't
pin a section marked so: that's how a person hands a rule back to the system. A voice the system
has never saved has no copy, and all of it is the person's: the first save pins every rule and
claim not marked `pinned = false`, and records nothing. A read-only document isn't pinned, and a
save made for the person's edits alone never stops a learn. Learns, answers, recounts and
consolidations say what they pinned. `docs/decisions/0027` says why.

A rule bans things with `[[banned]]` entries in its block:

```toml
[[banned]]
word = "whilst"
alternatives = ["while"]

[[banned]]
pattern = ",\\s+so\\b"
description = "a comma, then so and what follows from it"
alternatives = ["end the sentence at the comma", "a semicolon"]

[[banned]]
description = "carry as a verb, standing in for a plainer one"
examples = ["each project folder carries a README", "the heading carries the stakes"]
alternatives = ["has", "holds", "includes"]
```

An entry is a word or phrase (`word`, one form or a list of them), a pattern (`pattern`, a regular
expression, with an optional `description` of what it matches), or a loose pattern: a `description`
and at least one of its `examples`, for a speech pattern too loose for a regular expression.
`alternatives` are what the voice says instead, one or many, as text or a list; they're optional. A
rule's `pinned` and `evidence` go before its first entry. `docs/decisions/0014` says why.

`examples/voices/default/` is my own default voice, the rules learned from my edits, with the
examples that came from work rewritten.

## The Model

The core asks a model for text through one port: a system prompt, which holds the voice's rules,
and a prompt; back comes the text, the tokens it used, and which model answered. A refusal, an
answer cut off, a model that can't be reached and a request the API won't take each have an error
of their own, and none of the SDK's leaks through.

The adapter is Claude, through Anthropic's SDK: Claude Opus 5.5 at medium effort unless a voice's
`voice.toml` says otherwise, under `[model]` with `name` and `effort`; effort levels depend on the
model, and a voice naming another model sends none unless it sets one. The voice's rules are cached
across calls. If Claude declines, the API runs the request again on a fallback model before giving
up. Credentials come from `ANTHROPIC_API_KEY` or an `ant auth login` profile. `docs/decisions/0007`
says why.

`ClaudeCodeModel` is the same model on a Claude subscription, with no API key: it runs Claude Code
headless (`claude -p`) on the person's own login, and counts against the subscription's usage limit.
Each call runs confined, in an empty folder of its own: the voice as the system prompt, no tools, no
MCP servers, the person's settings ignored, no session saved, and an environment with no API keys,
gateways or other providers in it. It takes the same settings from `voice.toml`. Claude Code is
named in `VOICE_LEARNER_CLAUDE_CODE`, or found on the PATH or in the VS Code extension, the newest
that runs first; in CI, a token from `claude setup-token` in `CLAUDE_CODE_OAUTH_TOKEN` stands in for
the login. `docs/decisions/0016` says why.

## Writing in a Voice

`draft_into` drafts a new document from a request, and `rewrite_in_place` rewrites one, both in a
voice. The model gets one system prompt per voice, built the same way every time: the rules, the
essence and the illustrative pairs, with the `voice` blocks taken out. What the model wrote goes
into the document, and a baseline of it is kept beside the document in `.voice/`: the text, what
it started from (the request, or the person's original for a rewrite), the voice, the model and
the time. Learning will diff the person's edits against that baseline.

```python
from datetime import UTC, datetime
from pathlib import Path

from voice_learner.adapters.claude import ClaudeModel
from voice_learner.adapters.voice_folder import VoiceFolder
from voice_learner.adapters.workspace_folder import FolderWorkspace
from voice_learner.core.writing import draft_into

voice = VoiceFolder(Path("examples/voices/default")).load()
written = draft_into(
    "notes/update.md",
    "a short status update on the rollout",
    voice=voice,
    model=ClaudeModel.from_settings(voice.settings),
    workspace=FolderWorkspace(Path(".")),
    now=datetime.now(UTC),
)
print(written.usage)
```

Nothing the person wrote is lost. Drafting over a document that exists, or over a document's
baseline, is refused unless the call passes `replace=True`. An edit the person saves while the model
is answering wins, and the model's text isn't written. A read-only document is left alone, and a
rewrite keeps the original in its baseline. The path, the permissions and the time are checked
before the model is asked. `docs/decisions/0008` says why.

`MemoryWorkspace` keeps documents and baselines in memory, for writing without files.

## Recording Edits

Learning starts by recording what the person changed, as pairs in the voice's `pairs.jsonl`:

```python
from datetime import UTC, datetime
from pathlib import Path

from voice_learner.adapters.before_after import from_git
from voice_learner.adapters.claude_code import ClaudeCodeModel
from voice_learner.adapters.voice_folder import VoiceFolder
from voice_learner.adapters.workspace_folder import FolderWorkspace
from voice_learner.core.learning import learn_from_file, learn_from_texts
from voice_learner.core.pairs import Reason

voice = VoiceFolder(Path("my-voice"))
learn_from_file(
    "notes/update.md",
    workspace=FolderWorkspace(Path(".")),
    store=voice,
    now=datetime.now(UTC),
    reason=Reason(text="always lead with the answer"),
    model=ClaudeCodeModel(),
)

before, after, context = from_git(Path("."), "notes/plan.md", "HEAD")
learn_from_texts(before, after, store=voice, now=datetime.now(UTC), context=context)
```

`learn_from_file` diffs a document the system wrote against its baseline, records the change, then
moves the baseline on to the text it read, writing only the baseline: the next learn records only
what changed since. `learn_from_texts` takes a before and an after made anywhere: two files
(`from_files`), or a file at a git ref and as it is now (`from_git`), for a repo that commits a
draft before editing it. The ref is recorded as its commit.

Each changed paragraph is one pair, a heading or a list item included: an edit, a paragraph cut
(nothing after) or one added (nothing before). Code, tables and comments aren't paragraphs, and a
paragraph only moved or rewrapped isn't a change; one moved and edited is an edit. A reason, if
given, goes with every pair of the learn, and a pair says whether its before was the model's text or
the person's own. The record keeps each pair once. `docs/decisions/0015` says why.

## Reasons and Questions

A reason does what a diff can't: it says whether an edit holds always, or only this once. The tags
`this-once` and `fact` settle it in code: the edit is a one-off. Its pairs are recorded and kept from
the learner. The words in a reason are the model's to read, one call per learn, as one of four:

- a one-off, as the tags are
- a rule for the person's writing, all of it or one kind of it. It's added at the end of
  `WritingStyle.md` on this one instance, in the person's words as far as they go, dated, with any
  word it bans and what they wrote instead. A rule the voice has already is named, and gains any
  word the reason bans that it didn't
- a note, which goes with the pairs as they're learned from
- unclear: the model writes a question for the person, and the pairs wait for the answer

An edit with no reason whose after breaks a rule its before kept asks too: was it this once, or is
the rule wrong? `answer_question` takes the answer as a reason, read the same way with its question;
an answer that says the rule is wrong counts against it. `learnable` gives the pairs the learner
learns from: all but the one-offs and those waiting on an answer. `ask_broken_rules = false` under
`[learning]` in `voice.toml` switches that question off, and the edit is learned from at once;
edits waiting on a question asked before still wait for its answer.

A learn saves a stated rule first, the questions next and the pairs last. A reason that can't be
read, or a rule or a question that can't be saved, records nothing, and the learn can be tried
again. Edits with no reason are recorded even when the voice can't be read, unchecked against its
rules. With no model, or with `read_reasons = false` under `[learning]` in the voice's
`voice.toml`, the words go with the pairs unread and tags alone are acted on.
`docs/decisions/0017` says why.

## Evidence

Each rule shows how far the record bears it out, in its `voice` block:
`evidence = { for = 3, against = 1, own = 2 }`. For a rule code can check (a banned word, phrase or
pattern), the pairs the learner learns from are checked on both sides. An edit that takes out what
the rule bans counts for it, and one that puts it in counts against it; another form of the same
word is the same find. A paragraph the person added is their own writing, and so is each paragraph
of the samples in the voice's `samples/` folder, quotes left out: each one that breaks the rule
counts in `own`, a sign the rule is wrong or too broad. A paragraph cut, and text left alone, count
for nothing. An edit asked about because it broke a rule counts against the rule only if the answer
said the rule was wrong. One edit counts once, however often it's recorded.

The rules code can't check are the model's to judge. A rule that bans nothing code can find is
judged as written, and a rule's loose patterns by their descriptions and examples, beside the words
code finds. The question is the one code answers, whether a text breaks the rule, and the verdicts
count the same way. The model is asked once per edit, about both its texts, and once per paragraph
of own writing, with the rules in the system prompt where it caches them. Each verdict is kept in
`judgments.jsonl`, one per text and rule; a text is asked about once. A rule whose prose or loose
patterns change is judged again, and its counts start over. Under `[learning]` in `voice.toml`,
`judgments` is how many edits and paragraphs one recount asks about; the rest wait for the next,
each report says how many, and 0 switches the judging off, the asking and the counting alike.

The counts are taken again from the whole record after every learn, every answer and every
consolidation, judging first when there's a model, and saved when they change; `recount` does it on
its own. Samples that can't be read are left out, and the edits counted without them.
`count_bans = false` under `[learning]` stops code counting: only the person's answers about
broken rules and the model's verdicts count. A count that falls to nothing goes from the rule's
`voice` block on the next learn, as the model's do with `judgments = 0`, and comes back with the
switch. `docs/decisions/0018` and `docs/decisions/0022` say why.

## Word Swaps and Cuts

The words a person swaps and cuts are counted across the record, by code. Each edit is aligned word
by word, in any case and without punctuation or dashes. A run of up to three words replaced by up to
three is a swap, and one taken out with nothing in its place a cut; longer changes are rewrites. A
change that holds a fact (a number, code, a link, a name) is left out, and so is a phrase of common
words alone (the, of, it...). A phrase counts once a learn, however many paragraphs take it out:
a word renamed across a document is one decision. A learn that writes the phrase anywhere puts it
back.

A phrase taken out in more learns than it was put back in, by the voice's `graduate_after` or more,
is a candidate: a phrase the voice could ban, with what the person wrote in its place as the
alternatives. One a rule bans already is a candidate only for an alternative its rules lack that
reached the threshold itself. One a rule gives as what to write instead is no candidate: banning it
would contradict the rule. A learn, an answer and `recount` report the candidates and graduate
none of them: graduating them is consolidation's job. `count_swaps = false` under `[learning]`
switches the candidates off: no phrase is offered, and none graduates. The words are still tallied,
for the graduates a person takes out of the rules. `docs/decisions/0019` says why.

## Preferences

An edit given no reason still shows something. The recount after a learn puts each one to the model,
a learn's edits in one call, and asks what preferences for writing they show: something that would
hold in the person's next text, on another subject. A fact put right, one word swapped for another
(code counts those) and what the rules say already are left out, and most edits show few
preferences or none. An edit a question was asked about isn't read; the answer is its reason.

The same habit comes back in other words each time, and matching the wording would never count it
twice. The model sees the preferences on record beside the edits, and names the one an edit shows
again, or goes against. What it said is kept in `preferences.jsonl`, and an edit is read once. Edits
it can't answer for, a refusal or a reply with nothing usable, are read once more after the rest and
then left alone. A preference counts once a learn, less the learns that go against it. One that
reaches the voice's `graduate_after` is ready to become a rule, and a learn, an answer and `recount`
report it beside those just read. The MCP server's `voice` lists them all, with their counts.

`inferences` under `[learning]` in `voice.toml` is how many calls one recount makes, the newest
learns first; the rest wait for the next learn or answer, and 0 switches it off, the asking, the
counting and the graduating alike. `docs/decisions/0028` says why.

## Graduation

`consolidate` graduates candidates into `WritingStyle.md`. A new word goes into one rule at the end,
"Learned Word Choices", made the first time it's needed, as a banned entry with what the person
wrote in its place; a word a rule bans already gains its new alternatives in its own entry, unless
the rule is pinned. A phrase with punctuation between its words is left out: a ban couldn't find it
as the person wrote it.

Before it graduates, the replay gate checks it. Up to `replays` past edits whose before holds the
word, the most recent first, are rewritten in the voice; a rewrite that holds the word is fixed for
it alone, as the cut pass would once it's banned, a fix that isn't a cut thrown away. For new
alternatives to a ban, the fix with them is held against the fix with the ban as it stands. Each is
held against what the person wrote, in words changed. The gate only vetoes: a candidate is blocked
when its fixes sit further from the person's text by more than half a word an edit, on average.
With the cut pass off, nothing enforces a ban in drafts, and candidates graduate without the gate.

A preference that's ready graduates as a rule of its own at the end of `WritingStyle.md`, with the
model's title and statement and the date. Its gate asks first whether it contradicts a rule the
voice has; one that does is vetoed, and the report names the rule for the person to change or take
out. Then it replays the edits that showed it: each before is rewritten in the voice, then changed
only where it breaks the new rule, and the two are held against what the person wrote as a word's
are. The gate runs with the cut pass off too, since a drafter reads a prose rule. An edit read as a
paragraph cut and another added can't be replayed, and a preference shown only by those graduates on
the first question alone. A `WritingStyle.md` that's read-only stops a consolidation before its gate
asks the model anything.

Every graduation and veto is recorded in `graduations.jsonl`, and so is a graduate the person has
since taken out of the rules, when a learn, an answer, a recount or a consolidation notices it. A
word vetoed or taken out comes back as a candidate once it's been taken out in as many more learns
as the threshold. Under `[learning]` in `voice.toml`,
`graduation = "automatic"` consolidates after every learn (`manual`, the default, waits to be
asked), and `replays` sets how many edits the gate rewrites, 4 by default; 0 switches the gate
off. `docs/decisions/0020` says why.

## Checks and the Cut Pass

`check(voice, text)` finds the banned words, phrases and patterns in a text with plain code, and
returns each place with the rule, the line, what it found and the alternatives. Words are found
whole and in any case, and a phrase across any spacing; patterns are regular expressions. Only prose
is checked: fenced code, code spans, link targets, URLs and HTML are skipped. A code block marked by
its indent alone is checked as prose.

After every draft or rewrite, a second model call only cuts. It gets the draft back with what the
checks found and what the voice says instead, and the loose patterns code can't find, with their
examples, and is told to cut, or make the smallest change that brings a sentence within the rules,
and to add nothing; a rewrite's cut is also told to keep every fact the person's text held. The
rules nothing bans are the model's to judge. A cut more than a tenth longer than the draft, or with
fewer than half its words from it, is thrown away, and so is a cut pass that fails: the draft goes
in. A voice with nothing in it yet skips the pass, and a voice can switch it off with `cut_pass =
false` under `[writing]` in its `voice.toml`. What the checks find in the text written comes back
with it. `docs/decisions/0009` says why.

## The MCP Server

The verbs are MCP tools, for Claude Code or any other MCP client: `draft`, `rewrite`, `check`,
`learn` and `voice`, with `answer` for the questions the learner asks and `consolidate` for
graduating candidates, phrases and preferences alike, when the voice's graduation is manual. The
server runs over stdio. It starts with one or more voice folders, the first of them active; `voice`
shows the active voice layer by layer, with the questions waiting for an answer, and switches to
another by name. Documents are named by their path inside the workspace folder, and nothing outside
it is read or written. The model is Claude through Claude Code on your own login, or the API with
`--backend api`, built from the active voice's settings when a call first asks it.

```sh
uv run voice-learner-mcp --voice examples/voices/default --workspace ~/notes
```

Each tool returns its report as text and as structured content: what a draft wrote and what the
checks still find in it, what a learn recorded and the phrases the voice could ban, the layers of
the voice. A refusal from the core (a document that exists, a bad tag, a model that's down) comes
back as the tool's error in the core's words; a refusal before anything is written writes nothing,
and one after a partial write names what was saved. The SDK is an optional
extra of the package, `ai-voice-learner[mcp]`, so a library user doesn't install a web stack. In
the checkout, `uv sync` installs it. `docs/decisions/0021` says why.

### Claude Code

Claude Code starts the server itself. Run `uv sync` in the checkout first, so the first start
answers Claude Code before it gives up on the handshake. Then, in the project you write in, with
the checkout and your voice folder at their full paths:

```sh
claude mcp add voice-learner -- uv run --project /path/to/ai-voice-learner voice-learner-mcp \
    --voice /path/to/my-voice --workspace .
```

The workspace is `.`: Claude Code starts the server in the folder it runs in, so documents are
named by their path in the project. That line writes the server into your own Claude Code config
for this project, which is where paths from your machine belong. With `--scope user` it serves
every project you open. With `--scope project` it goes into a `.mcp.json` in the project, shared
through git and approved by each person the first time Claude Code starts there; that fits only
when the paths hold on every machine, or are written as `${VAR}` expansions, which `.mcp.json`
resolves from the environment. The file reads:

```json
{
  "mcpServers": {
    "voice-learner": {
      "type": "stdio",
      "command": "uv",
      "args": [
        "run", "--project", "/path/to/ai-voice-learner", "voice-learner-mcp",
        "--voice", "/path/to/my-voice",
        "--workspace", "."
      ]
    }
  }
}
```

`claude mcp list` shows whether it connected. A server that fails to start with no more said is
usually `uv` missing from the PATH Claude Code was started with, an IDE's most of all: give the
full path `which uv` prints as the command. Once a release carries the server,
`uvx --from 'ai-voice-learner[mcp]' voice-learner-mcp` takes the place of `uv run --project`.

## The Eval

The proof is a measured eval: how much less a person edits a draft rewritten in their voice. The
first data set is PRELUDE's benchmark, where a model plays users with hidden preferences and edits
what an agent writes. `eval/` runs it against the model's cold answer, that answer rewritten in a
voice, rewritten after samples of the user's own writing, or rewritten in a voice the package
learns from that user's edits as the run goes, on a machine or by hand from the Actions tab. A
second set mines a writer's own edits from a repo's history and scores the held-out ones against
the voice learned from the rest; the set stays private, and only its numbers are published.
`eval/README.md` says how to run both and where the port departs from the paper; `eval/RESULTS.md`
keeps the numbers, dated, and `eval/chart.py` draws the chart above from a run's trials.

## Development

Needs [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run pre-commit install

uv run pytest                      # tests, with network access blocked
uv run mypy                        # types, strict
uv run ruff check                  # lint
uv run ruff format                 # formatting
uv run pre-commit run --all-files  # lint, formatting, types, file checks, staged secrets
uv run pre-commit run gitleaks-history --hook-stage manual  # secrets in every commit
uv run --group eval python eval/run_prelude.py --help      # the PRELUDE eval
```

The secret scan is gitleaks, which pre-commit builds the first time it runs, with a Go toolchain it
downloads for the purpose.

CI runs the hooks, scans every commit in the history for secrets, builds the wheel and runs the
tests on every pull request, across the supported Python versions. Dependabot proposes dependency
updates weekly, and security fixes as soon as they're published. `docs/decisions/0004` says how.
Main takes changes only through pull requests, and a pull request merges only once the checks
pass; `docs/decisions/0025` says how.

`CONTRIBUTING.md` says how a change gets in, and which rules the checks hold it to.

## Releasing

1. In a pull request, run `uv version X.Y.Z`, which sets the version in both `pyproject.toml` and
   `uv.lock`, and give the version a section in `CHANGELOG.md`
2. Once it's merged, tag main and push the tag:

   ```sh
   git switch main && git pull
   git tag vX.Y.Z && git push origin vX.Y.Z
   ```

The tag starts the release workflow. It runs CI on the tagged commit, and refuses a tag on a commit
that isn't on main, a tag that doesn't match the version, and a version with no changelog notes.
Then it builds the package, checks its metadata, publishes it to PyPI through trusted publishing,
and creates the GitHub release with the changelog section as its notes; a pre-release version gets
a GitHub pre-release. `docs/decisions/0003-releases.md` says why it works this way.

Only an admin can push a `v*` tag, and only those tags can publish to PyPI.

If a job fails, retry it with "Re-run failed jobs". "Re-run all jobs" uploads to PyPI again, PyPI
refuses files it already has, and the GitHub release is skipped.

## License

MIT
