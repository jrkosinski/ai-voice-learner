# Unknowns

What's open, newest first, dated.

## 2026-12-20

- **Whether preferences make drafts better hasn't been measured.** The gate says each one doesn't
  make them worse on the edits it came from. `run_past_edits.py --inferences N` builds the voice with
  them; the comparison with a build without hasn't been paid for
- **A reshaped paragraph can't be replayed.** An edit that keeps less than half the words is read as
  a paragraph cut and another added. The model still sees both and can find the preference in them,
  but the gate needs a before and an after. A preference shown only that way graduates with nothing
  replayed
- **The gate's margin was set for words.** A preference changes more of a text than a banned word
  does, and half a word an edit may veto a good rule whose fixes are worded differently from the
  person's. Live, two gates passed with room: 6 words from the person's text against 13, and 8
  against 23
- **Matching is the model's alone.** It decides whether two preferences are one. Two wordings it
  keeps apart are counted apart, and each takes longer to graduate; two it joins wrongly make a
  rule of the first one's statement. Nothing checks either yet
- **The statement is the first edit's.** A preference keeps the words it was first stated in, however
  many later edits would sharpen them. Rewording a rule from all its edits is consolidation's
- **Every preference on record goes in each call.** The list grows with the record, and a voice with
  hundreds will pay for them in every call. Embeddings could narrow it to the nearest; a small local
  model would do
- **A rule that says the same in other words doesn't hold a preference back.** The model leaves out
  what the rules say when it reads an edit, but a preference counted before the person wrote that
  rule, or whose own rule the person retitled and reworded, can graduate beside it. Its title and
  its statement are all that's compared
- **Whether a rule contradicts another is the model's word.** Live, it named the rule that did and
  passed rules that added or narrowed, on every try of a few. A voice with many rules hasn't been
  tried
- **Live, the model named a rule by its number as if it were a preference.** The voice's rules are
  numbered, and so were the preferences. They're labeled `P1` on now, and it hasn't come back in the
  few runs since

## 2026-12-14

- **A renamed section reads as one taken out and one added.** Sections are matched by title, and
  the added one is pinned. A rename with its text kept could be matched by its body; it isn't yet
- **The preamble isn't compared.** An edit above the first section isn't recorded, and pins
  nothing
- **Learned Word Choices pinned still takes new words.** Its bans are the person's, and grow no
  alternatives, but a new word graduates into its block. Whether a person who edits that section
  expects the system to keep adding to it hasn't been asked
- **A save and its copy aren't written together.** The copy is written just after the document. A
  failure between the two leaves the copy behind the file, and the next save reads the system's own
  change as the person's: pinned, and recorded as their pair
- **An existing voice is pinned whole on its first save after this change.** Every rule and claim,
  the system's own Learned Word Choices included. The past-edits eval pins the rules it starts from
  the same way, and a rerun can graduate less than 12 December's did for that alone
- **A pinned rule the evidence turns against stays as it is, silently.** Consolidation doesn't act
  on evidence yet; when it does, a pinned rule should be reported, not changed
- **Two processes on one voice can read each other's saves as the person's.** The copy is read
  just before a save, after the document; a save by another process in between would be recorded
  as the person's pair, then the save refused. Two writers to one voice aren't handled anywhere yet
- **A read-only document is noticed again at every count.** Its pins can't be written and its copy
  isn't kept, so each count compares it afresh, records nothing new and writes nothing

## 2026-12-13

- **The properties test what their generators make.** The hunk properties join pieces of Markdown
  at random, and the swap properties draw from a short list of words. A construct neither makes (a
  nested list, a word with an apostrophe, a sentence in another language) is tested only by the
  examples
- **Several properties pin behavior the earlier entries call open.** A word renamed in separate
  learns counts once in each, two capitalized words swapped at a sentence's start are read as names,
  and common words alone are never counted. Changing any of them now means changing a property
  with it
- **The rulesets in the repo and the ones GitHub enforces can drift apart.** Review reads
  `.github/rulesets/` and the tests check it against the workflows; GitHub enforces what was last
  applied by hand. Comparing the two needs a check that can reach GitHub, which the tests can't
- **A direct push to main hasn't been tried.** GitHub lists the rules in force on main, and this
  change merged under them. A push sent to watch it refused would land on main if the pull request
  rule didn't hold, and with force-pushes refused it would stay in main's history behind a revert
- **An admin can still move a release tag.** The tag rule binds writers who aren't admins. A tag the
  owner moves after its release would leave the GitHub release pointing at a commit PyPI's files
  weren't built from. GitHub's immutable releases setting may close that; it hasn't been looked at
- **The `pypi` environment's rule is set by hand.** The rulesets are files in the repo; the
  environment's tag rule is a command in decision 0025, and nothing checks it's still set
- **The evals don't measure the broken rule's question.** Both switch it off, since nothing in a
  run answers it (decision 0026). What asking costs or saves a person, edits held back until they
  answer, goes unmeasured
- **A swap into a banned word from another word can still graduate.** A rule's own alternatives
  aren't offered, but a person who writes a banned word in place of some third word, often enough,
  makes that word a candidate with the banned word as its alternative. The voice would then send
  the writer through the banned word to the ban's alternative. Not seen yet
- **Switching code's counts off changes only what the rules show.** Evidence doesn't act on a rule
  yet, and drafting reads the rules without their `voice` blocks. Until consolidation narrows or
  retires rules by their counts, an ablation with `count_bans` off should cost the same as one with
  it on

## 2026-12-12

- **The README's example is one draw.** The model sets no temperature, and the first request
  tried, a plain note, came back nearly the same cold and in the voice. The proposal shown gives
  the voice room, and it was drawn once; a reader who reruns `eval/draft_example.py` gets another
  pair of drafts
- **The cold draft's empty system prompt is the adapter's word.** On the subscription the cold
  draft runs through Claude Code with an empty system prompt file, which the adapter says replaces
  Claude Code's own; that an empty file is taken as an empty prompt, and not as none given, hasn't
  been checked against Claude Code itself. The API backend sends the empty prompt as it is
- **The chart is redrawn by hand.** `eval/chart.py` runs when someone runs it; a run that lands in
  Actions doesn't redraw the README. The scheduled eval is where that would go
- **An SVG's text depends on the viewer's fonts.** The chart names a system sans and sizes its
  columns for it; a font with wider digits could push a value label past the right margin on the
  longest bar
- **The learned pairs changed nothing in the past-edits voice.** Across 92 paragraph edits, no word
  was swapped or cut often enough to come up for graduation at the example voice's threshold, and
  the voice scored is the hand-learned rules. Whether a lower threshold, or the rules code can't
  check once the model's verdicts narrow and retire them, would let the learner earn some of the
  number is the next thing to measure
- **The held-out version answers the cold draft, not the rewrite.** The past-edits cost charges a
  rewrite for every change the writer would have left, with no one to re-edit the rewrite. A
  simulated owner, as PRELUDE's user is, would measure the rewrite on its own terms, at the price
  of trusting a model to play the owner
- **Fourteen held-out pairs.** The curated set is what `learn-tone` kept as examples; one pair moves
  the mean. The set grows as the owner edits, and the number should be read again when it has
- **The samples arm shows five paragraphs from other documents.** PRELUDE's `Samples` shows a
  user's whole revised texts of the same task; the past-edits samples are the latest five training
  paragraphs, about whatever they were about. A fairer samples arm might pick the five most like
  the draft, as PRELUDE's baselines did by embedding
- **The PRELUDE learning run hasn't been paid for.** `Learning` is built and tested on fakes. Its
  voices graduate after two learns, the owner's guess for a user with forty messages; the first run
  says whether that's too eager, too slow, or whether the gate vetoes what two learns teach. The
  consolidation after every learn can run the gate several times per user over a run
- **The past-edits voice consolidates once, at the end.** A voice lived in would consolidate as it
  learned, with automatic graduation, and the gate would replay fewer past edits each time; the
  one-shot build may graduate the same patterns, or not. Nothing graduated this time, which left
  the question unasked
- **CIPHER's numbers are read off a paper, not rerun.** Means per message from the paper's
  cumulative costs, under GPT-4 and 200 rounds over three seeds, beside 20-message, one-seed runs
  under Claude. The comparison that counts, CIPHER under this port's user, waits for the paper
  phase
- **One call over every rule is coarse.** Live, the model passed "Two things are missing here, and
  the first is decisive" under the framing rule, which bans that sentence by example, while finding
  the overclaim, the sweeping negative and the AI markers in the same paragraph. A call per rule, or
  a rule's examples quoted in the question, might catch it, at a cost in calls or prompt
- **A text is judged alone, with the edit in view.** The model sees both texts of an edit and gives a
  verdict on each; whether seeing the after sharpens or biases the verdict on the before is
  untested, and a paragraph of own writing is judged with no edit at all
- **The backlog drains at the cap.** A record of a hundred and some edits at the default cap takes
  several learns to judge through; only raising `judgments` in `voice.toml` does it in one go. A
  verb that judges everything waiting would do it on demand
- **A learn in automatic graduation judges twice.** Its own recount and the consolidation's each
  judge up to the cap
- **The verdicts don't name the model.** A voice that switches models keeps the verdicts the old one
  gave; a model's name in the record would let a recount tell them apart
- **A cut paragraph gives no evidence.** Live, an edit that cut a paragraph and added a new one in
  its place was judged on the added paragraph alone, as own writing; the hunking saw a cut and an
  addition, not a rewrite

## 2026-12-11

- **The Claude Code config names the checkout and the voice by their full paths.** Until a release
  carries the server, `uv run --project` needs the checkout; after one, `uvx` takes its place and
  only the voice folder stays a path
- **The server's reports have no version.** Their shape is the report dataclasses', published as
  each tool's output schema; a client that saved one reads it against the shape of the day
- **Parallel tool calls race the voice switch.** Tools run on worker threads, and a client may send
  several calls in one turn: a `voice` switch in the same batch as a draft leaves which voice
  drafted to the scheduler. The tool's description asks for a turn of its own; a voice argument on
  every tool would settle it, at the cost of naming the voice on every call
- **The `mcp` SDK is pinned from 2.3.0, within 2.x.** 2.0 renamed FastMCP to MCPServer and moved the
  transport settings; the next major may move again. The tests go through the SDK's own in-memory
  client, so a change there shows in them
- **A draft fills what the request leaves out.** Live, a request with no branch name and no list of
  tools drafted brackets for them. That's the model doing as asked; the tool's description now says
  to give the facts

## 2026-12-09

- **The gate's margin is a first guess.** Half a word an edit, on average. Live, on the two
  candidates in my mined edits at two, one sat a third of a word closer with the rule and passed;
  the other sat a word further, as I'd kept it in half the edits, and the margin vetoes it
- **The gate replays the edits a candidate came from.** Those favor it; the veto catches the edits
  where the person kept the word. The eval's held-out pairs never feed it
- **A rewrite's drift dwarfs a word.** Rewrites sat 12 to 22 words from what I wrote; only the fix
  for the word itself is compared, and the fix is trusted to change only the word
- **A graduate's prose doesn't name it.** The learned rule's words live in its `voice` block, which
  the drafter doesn't read; the cut pass enforces them

- **My mined edits hold no candidate at three.** 123 edits, counted once a learn, give none at the
  default threshold and three at two. Whether a voice's own record, learn by learn, gives more
  shows once it grows
- **A term renamed in separate learns looks like a habit.** Counting once a learn stops a rename
  across one document; the same rename in three documents, learned apart, is three
- **Common words alone aren't candidates.** Swapping "that" for "which", or cutting "so", is
  sometimes the voice's own habit; those aren't offered
- **Learns run as a batch can merge.** Learns at one time, through one channel, with one context and
  reason count as one; a batch of them counts a habit once
- **A swap at a sentence's start can read as a name.** Two capitalized words swapped there are taken
  for names, a fact, as the miner takes them

## 2026-12-08

- **Only rules code can check have counts.** Most rules are prose, and loose patterns need the
  model; their counts stay as they are until the model judges which pairs touch them. Closed
  2026-12-12: the model judges them, decision 0022
- **A count isn't a verdict yet.** Nothing narrows or retires a rule that keeps losing, or flags one
  the person's own writing breaks; consolidation will, and its thresholds are unset
- **Own writing may not be unassisted.** A paragraph added to a draft is counted as the person's own,
  though the draft around it may have shaped it. A quote added to a draft loses its marks in the
  pair, and counts too
- **Counting reads the whole record each learn.** Fine at thousands of pairs; a record far larger
  would want the counts kept as it grows

## 2026-12-07

- **How well the model reads a reason is untried at scale.** Five reasons were read live, and four
  came back as meant. "The board likes it this way", read twice, was unclear once and a rule for
  board papers the next: a reason on the line between the two can go either way. How often a one-off is
  read as a rule, or a rule as a note, shows once people give reasons with real edits
- **A stated rule is worded by the model.** It's asked to keep the person's words as far as they
  go; how close it stays shows in the rules it writes
- **An edit that breaks a rule always asks.** One that quotes a banned word, or writes about it,
  asks every time; whether that's too often shows in use
- **Nothing shows the questions yet.** They wait in `questions.jsonl`, and their pairs with them,
  until the CLI or another surface shows them and takes the answers
- **A rule has no scope.** "In board papers" is written into the rule's text; drafting applies
  every rule to every document
- **An answer against a rule only counts.** The rule keeps banning what it banned, and the next
  edit like it asks again, until consolidation narrows or retires a rule that keeps losing

- **A long eval may reach the subscription's usage limit.** How many messages a limit allows, at
  Opus and medium effort, shows on the first runs; a run that reaches it stops after three failures
  in a row and keeps what it finished
- **Claude Code adds to every call.** A few hundred tokens of its own in the prompt, and a little
  on a small model for its housekeeping. A run on the subscription and one on the API see slightly
  different prompts
- **Claude Code's error shapes were read from its binary.** How it reports a refusal, a cut-off, a
  login refused and the usage limit comes from the strings in the release on this machine, not
  from seeing each happen
- **Claude Code's flags can change.** The adapter uses `--system-prompt-file`, which its help
  doesn't list; the workflow pins a release, and a new one may need checking

- **A paragraph is the unit of an edit.** Two edits in one paragraph are one pair, and an edit that
  joins or splits paragraphs is a cut and an addition. Whether the learner needs finer pieces shows
  once it reads the pairs
- **A paragraph added is in the record with nothing before it.** It's the person's writing more
  than an edit of the model's; the learner has to tell the two apart
- **A baseline moved on no longer holds the model's draft.** The draft lives on in the pairs
  recorded from it
- **A paragraph moved far and edited is lost as an edit.** Pairing looks a hundred places either
  way; one moved further is recorded as a cut and an addition. A reformat that edits a word in
  every item of a 1,500-item list takes a few seconds

- **A loose pattern is only as good as the model's reading of it.** The cut pass looks for it from
  its description and examples; how often it finds one, and how often it finds one that isn't
  there, shows on the first live runs. A voice with the cut pass off never looks for it
- **Alternatives are written by hand for now.** The learner can fill them from the edits: a word
  swapped for the same word across several edits is a banned word with its alternative

## 2026-12-06

- **About half the mined pairs are voice edits.** A spot-check of ten from the first run of the
  miner found about half swap or cut words for how they read; the rest swap content words, which
  code can't tell from style. A model judging each pair would sort them, once there's a key on the
  machine that holds the set
- **The curated pairs taught the example voice.** The example voice's rules graduated from the same
  curated pairs the past-edits set holds out for testing. Scoring the example voice on them would
  score it on its own lessons; a voice learned from the training pairs alone can be scored on them
- **The past-edits set is on one machine.** It lives outside every repo, with no backup; the miner
  makes it again from the history

- **A rewrite may hold back from what PRELUDE's users want.** The rewrite keeps the text's facts,
  the order of its points and its Markdown structure, and several users want a different form:
  bullet points, questions and answers, a tweet. A voice or samples that call for that form pull
  against the instruction
- **The samples are revisions.** A user's samples are texts they rewrote from the agent's draft,
  which may sit closer to the draft than what they'd write from nothing

## 2026-12-05

- **The PRELUDE eval hasn't run.** There are no Anthropic credentials on this machine yet, and the
  `eval` environment has no key. Its data reading was tried on the smaller sources; CNN/DailyMail,
  Wikipedia and the Elsevier zip haven't been downloaded. The Eval workflow's first run will be the
  first time for both
- **A full run may not fit in a job.** GitHub stops a job at six hours. How long 200 messages take
  with a voice, at up to three calls to the writer and two to the user each, shows on the first
  full run
- **Its numbers won't compare with the paper's.** Claude plays the user where GPT-4 did, with no
  temperature to pin. How far a run varies from the next is unknown until it's been run more than
  once on a sample
- **The cold and voice runs draw their own cold answers.** Sharing one set between them would make
  the comparison exact, and the voice run cheaper
- **A failed message is dropped from the mean.** If failures cluster in one source, the mean leans
  away from it. Three failures in a row stopping a run is a first guess

- **The cut pass hasn't met the model.** Whether it cuts without rewording, and how often its
  edit is thrown away, shows on the first live runs. The limits on how much longer a cut may come
  back, and on how few of the draft's words it may keep, are first guesses
- **Indented code is checked as prose.** A code block marked by its indent alone, with no fence,
  is checked like the prose around it
- **A pattern that matches empty text gets past the refusal if it does so only rarely.** It's
  refused when a few probe texts show it; `check` skips the empty matches of one that gets past
- **A pattern can be slow.** Declared patterns are regular expressions written by the voice's
  owner and run as written; one that backtracks badly would stall `check` on a long text
- **The checks find a rule's own examples.** Run over the example voice's rules file, they find
  the banned words where the rules name them; a text that quotes a banned word to discuss it is
  flagged the same way

- **The drafting and rewriting prompts haven't met the model.** They're tested for what they send,
  against a fake; how well the drafts follow a voice, and whether the model keeps to "the text
  alone", shows on the first live run
- **A document and its baseline are written one after the other.** The document goes first; if the
  baseline then fails to write, the document has the model's text and no baseline to learn from
- **A baseline doesn't record whether it's been learned from.** Every baseline refuses the next
  draft or rewrite of its document unless the call passes `replace`. Learning will need a way to
  mark it, in a later version of the format
- **An edit can still lose a race with a write.** The document is checked just before the new file
  takes its place; an edit saved between that check and the swap is overwritten
- **There's no command line yet.** Drafting and rewriting are a library for now; the MCP server
  and the eval are the first callers planned

- **The Claude adapter hasn't called Claude.** It's tested against recorded responses through a
  mock transport, which runs the SDK's own request building and response parsing, but no request
  has reached the API: whether the cache is hit, how a fallback answer looks, and what the calls
  cost are unseen until the first live run
- **Missing credentials are checked on the client before a call:** no API key, no auth token, no
  credentials object. A way of signing in that the SDK only resolves when sending would get past
  that check, and its failure would be reported as whatever the SDK raises then
- **A fallback too busy to run is recognized as the docs describe it:** a refusal with a
  `recommended_model` and no fallback attempt in the usage. It hasn't been seen
- **The rules are cached only past the model's minimum.** A voice with only a few short rules is
  below the size the API caches, and pays full price for them on every call
- **Refusal fallbacks are a beta.** The adapter sends the beta header and `fallbacks: "default"`; if
  the beta changes or ends, requests may be refused until the adapter follows

- **Only `## ` headings start a section.** A heading written underlined (`Title` then `---`), or
  indented, is read as text in the section before it. A `voice` block counts only with its fence
  at the start of a line; one indented, in a list or a quote, is ordinary code. Nothing in the
  example voice does either
- **The check that keeps work phrases out of the example voice runs only on the owner's machine.**
  The phrases are in a private file, off this repo, and the test is skipped where that file isn't.
  An earlier version of the test, on a branch before it was a pull request, listed them in the
  open; GitHub keeps those commits by their exact hashes until it clears them
- **A save can still lose a race.** Saving checks the file twice, the second time just before the
  new file takes its place; an edit saved between that check and the swap is overwritten
- **A `voice` block's text is written as ASCII.** Any other character in its data goes in as a TOML
  escape (`\u2014` for an em dash), which keeps such characters out of the file and is harder to
  read when a block holds non-English words
- **Pinning isn't built.** `pinned` is read and written, but nothing yet tells a person's edit to a
  rule from the system's; that comes with layer 3 and the view. Closed 2026-12-14: the copy in
  `.written/` tells them apart, decision 0027

- **Two writers to one `pairs.jsonl` at once aren't handled.** Each append is one write in append
  mode, and the duplicate check reads the file first; two processes appending together could both
  write the same pair, or interleave. Nothing writes pairs from two places yet
- **A pair's id is 16 hex characters**, the first 64 bits of a SHA-256 of its content. A collision
  would drop a pair as a duplicate; at one writer's scale the odds are negligible, unchecked beyond
  that
- **What goes in a pair's context is open.** It maps names to text, and nothing uses it yet. The
  names (document, audience, medium, etc...) settle when the adapters that record pairs and the
  learner that scopes patterns are built

- **Dependabot's pre-commit updater hasn't changed anything yet.** Its first run after the merge
  passed for uv, the actions and the hooks, with nothing to update. How it handles the `# frozen:`
  comments beside the pinned commits shows on its first hook bump
- **Dependabot's uv and `required-version` can drift apart.** Dependabot's uv updater runs the uv
  its image bundles, and a `required-version` that excludes it stops every uv update, security
  updates included. The bound covers the whole uv release line the project uses; when either moves
  to a new line, the two have to be brought back together
- **The Go version for gitleaks is pinned by hand.** `language_version` in `.pre-commit-config.yaml`
  matches gitleaks's go.mod. A Dependabot bump of gitleaks doesn't raise it; Go's own toolchain
  switching covers a newer go.mod, at the cost of a second download
- **gitleaks catches what its rules know.** A key in a format with no gitleaks rule, or one split
  across lines, gets past it. GitHub's push protection, on for this repo, is a second check at push
  time with its own rules
- **The core's standard library list is a first guess.** `PURE_STDLIB` in
  `tests/test_architecture.py` holds modules that plainly do no I/O. The first real core code will
  show what's missing, and each addition is a decision for review
- **The purity check guards against accidents.** It catches I/O builtins used directly or passed
  as values, `__builtins__`, and I/O modules reached through an imported module. A deliberate
  bypass still gets past it: `getattr` with a string, or an I/O module reached through an object
  instead of a module. A name bound anywhere in a module counts for the whole module, which errs
  toward missing a shadowed builtin
