# Changelog

Every release, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/). The release workflow publishes a version's section as
its GitHub release notes.

## [Unreleased]

### Added

- Preferences: the model reads each edit given no reason for what it shows about how the person
  writes, names one on record when an edit shows it again in other words, and keeps what it said in
  `preferences.jsonl`. One shown in `graduate_after` learns, net of those against it, graduates as a
  rule of its own behind a replay gate. `inferences` in `voice.toml` caps the calls a recount makes,
  and 0 switches it off. On by default: a learn with no reason makes a model call it didn't before.
  A line in `graduations.jsonl` about a preference has a new field, which 0.0.1 refuses
- Main protected: changes only through pull requests whose CI checks pass, and release tags made
  only by an admin, as GitHub rulesets in `.github/rulesets/`; the `pypi` environment deploys only
  from a release tag
- Dependabot: weekly grouped updates for the Python packages, the GitHub Actions and the pre-commit
  hooks, each release a week old first
- A secret scan: gitleaks on staged changes at commit time, and on the whole history in CI
- The pair, one correction kept as a before and an after with its channel, time, context and
  reason, and `pairs.jsonl`, the file a voice keeps its pairs in
- The voice folder: rules and essence as Markdown sections with a `voice` block of data each,
  settings in `voice.toml`, read and written without changing a byte the system didn't own
- An example voice: the owner's default voice's rules
- The model: a port the core drafts through, and a Claude adapter (Claude Opus 5.5 at medium effort
  by default, the rules cached, refusals retried on a fallback model), chosen per voice in
  `voice.toml`
- Drafting and rewriting in a voice, as a library: `draft_into` and `rewrite_in_place`, with the
  voice as a cached system prompt and a baseline of what the model wrote kept in `.voice/`
- `check`, the rules' banned words and patterns found by plain code, and the cut pass: a second
  model call after every draft or rewrite that only cuts, switched per voice in `voice.toml`
- Banned entries in a rule's `voice` block: a word or phrase, a pattern, or a loose pattern
  described and shown by example, each with optional alternatives, which the findings and the cut
  pass include
- `MemoryWorkspace`: documents and their baselines held in memory, for writing without files
- `ClaudeCodeModel`: the model on a Claude subscription, through Claude Code run headless, with no
  API key
- Recording edits: `learn_from_file` records a person's edits to a document the system wrote, as
  pairs, and moves its baseline on; `learn_from_texts` records them from two texts, read from two
  files or from a git ref with `from_files` and `from_git`
- The workspace port's `keep_baseline`, writing a baseline without the document, and a baseline's
  `learned_at`, when a learn last moved it on
- `rewrite_prompt` and `tagged`: what a rewrite asks the model, and how it marks out a text, for
  code that rewrites with something other than a voice
- Reasons read: the tags `this-once` and `fact` mark a one-off, and the model reads the words as a
  one-off, a rule, a note or unclear. A rule stated is added to `WritingStyle.md`; one-offs are
  recorded and kept from the learner. Switched per voice with `read_reasons` in `voice.toml`
- Questions: an unclear reason, or an edit with no reason that breaks a rule, files a question in
  `questions.jsonl`, and its pairs wait for the answer; `answer_question` takes it, and `learnable`
  gives the pairs the learner learns from. The broken rule's question switched per voice with
  `ask_broken_rules` in `voice.toml`
- Evidence: each rule code can check counts the edits for it and against it, and the paragraphs of
  the person's own writing that break it, from their additions and a `samples/` folder. Counted
  again after every learn and answer, or with `recount`. Code's counts switched per voice with
  `count_bans` in `voice.toml`
- Word swaps and cuts: counted across the record by code, once a learn, facts left out. A phrase
  taken out often enough is reported as a candidate to ban, with the person's replacements as its
  alternatives, unless a rule gives it as what to write instead. Switched per voice with
  `count_swaps` in `voice.toml`
- Graduation: `consolidate` checks each candidate with the replay gate and writes the ones it lets
  through into the rules, recording every graduation, veto and removal in `graduations.jsonl`. Manual
  or automatic after every learn, and the gate's size, set in `voice.toml`
- The MCP server, `voice-learner-mcp`: the verbs as tools over stdio for Claude Code or any MCP
  client, with `answer` for the learner's questions and `consolidate` for manual graduation; one or
  more voices, switched by name; the `mcp` SDK as the package's `mcp` extra
- The README's chart and example: `eval/chart.py` draws the past-edits means as an SVG for each
  color scheme from a run's trials, and `eval/draft_example.py` drafts one request cold and in a
  voice; both committed under `docs/` and shown at the top of the README
- The eval's learner: PRELUDE run against a voice learned per user from their edits, with the
  learning's expense counted, and a writer's held-out past edits scored cold, in the voice learned
  from the rest of them and after samples of their writing; the numbers kept dated in
  `eval/RESULTS.md`, CIPHER's beside them. Neither eval asks about an edit that breaks a rule,
  which nothing in a run would answer
- The model's verdicts for the rules code can't check: each edit and paragraph of own writing
  judged once against the prose rules and the loose patterns, kept in `judgments.jsonl` and counted
  into the evidence beside code's finds; `judgments` in `voice.toml` caps how many a recount asks
  about
- The README's Claude Code section: the `claude mcp add` line and the `.mcp.json` that start the
  server from the checkout with uv
- The person's edits to the rules and the essence: every save keeps a copy of what it wrote in
  `.written/`, and before the next one each section that differs is recorded as a pair through the
  `layer_edit` channel and pinned. A pin the person takes off is kept as `pinned = false`, which
  hands a rule back to the system. A voice the system never saved is pinned whole on its first
  save. A pinned rule's bans gain no new alternatives; learns, answers, recounts and consolidations
  report what they pinned. 0.0.1 refuses a `pairs.jsonl` that holds a layer edit

## [0.0.1] - 2026-12-05

The first release, to prove the release pipeline. Nothing works yet.

### Added

- The package skeleton: a pure core, ports and adapters, and a test that holds the core pure
- CI on every pull request: the pre-commit hooks, a wheel build, and the tests on every supported
  Python version
- The release workflow: a version tag publishes to PyPI through trusted publishing and creates the
  GitHub release

[Unreleased]: https://github.com/jrkosinski/ai-voice-learner/compare/v0.0.1...HEAD
[0.0.1]: https://github.com/jrkosinski/ai-voice-learner/releases/tag/v0.0.1
