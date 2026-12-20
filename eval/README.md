# Evals

The evals measure how much editing a voice saves. They live in the repo and aren't part of the
package: they read data sets from the network and call models. Their own dependencies are in the
`eval` group, and their code is tested offline with the rest of the suite.

## PRELUDE

PRELUDE (Gao, Taymanov, Salinas, Mineiro and Misra, NeurIPS 2024) is a benchmark for learning a
user's preferences from their edits. Each article in a task goes to a simulated user with a hidden
preference tied to the article's source: a summary for young children, an email with no closing,
etc... The user judges what the agent wrote against its preference and, when it falls short,
rewrites it to suit. The cost is the edit distance between the agent's text and the user's, in
tokens. A lower cost means the user had less to change.

There are four agents, and each of the others differs from `Cold` only by a rewrite:

- `Cold` is the model's answer to PRELUDE's task prompt, the baseline
- `InVoice` rewrites a cold answer in a voice with `rewrite_in_place`, the package's own verb, cut
  pass included, with the model and effort the voice's settings name
- `Samples` rewrites a cold answer after samples of the user's own writing: the latest texts that
  user revised earlier in the run. It asks for the rewrite with `rewrite_prompt`, as
  `rewrite_in_place` does, with the samples in place of a voice, and the model and effort a voice
  that names none gets. It's the comparison the project's claim rests on, that edits teach more
  than samples. A user's first answer goes cold, with no samples to go on; the summary counts the
  answers rewritten
- `Learning` is the package as a learner. Each user gets a voice folder of their own, empty at the
  start, with the settings `LEARNING` in `voice_eval/prelude/agents.py` names: graduation automatic,
  the replay gate on, the model's judging off, no question about an edit that breaks a rule, which
  nothing in a run would answer, and a pattern graduating sooner than a person's voice would have
  it, since a user has few messages. After each message the user's edit is learned with
  `learn_from_texts`, and what graduates into the rules rewrites the next answer, as `InVoice` does.
  Until the voice holds something, the answer goes cold. What the learning used, the gate's calls,
  counts as the writer's: a learner's expense is part of its cost, as PRELUDE counted CIPHER's. A
  learn that fails is recorded on its message, which keeps its cost

The user is the article's source: each source's user is one person, as the package keeps one voice
per person. The loop calls each agent's `learn` with the user's edit after every message.

```sh
uv run --group eval python eval/run_prelude.py --task summarization --count 200 --seed 0 \
    --out runs/summarization-cold-0.jsonl

uv run --group eval python eval/run_prelude.py --task email --voice examples/voices/default \
    --out runs/email-voice-0.jsonl

uv run --group eval python eval/run_prelude.py --task email --samples \
    --out runs/email-samples-0.jsonl

uv run --group eval python eval/run_prelude.py --task email --learn runs/email-voices-0 \
    --out runs/email-learning-0.jsonl
```

`--learn FOLDER` keeps the users' voices under the folder, one each, named for the source with a
dash where its name has a slash, and won't write into a folder that exists; the voices are there to
read after the run.

Each message's record goes into `--out` as one line of JSON as soon as it's done: the source, the
preference, the article, the cold answer, the answer, the user's verdict and edit, the cost, the
models that wrote each, and the tokens each side used. A message that fails is recorded with its
error and whatever it had made, and left out of the mean. Three failures in a row stop the run: a
wrong model name or an outage would otherwise be paid for on every message. The run ends with a
summary: the mean cost, how many were accepted as written, and the tokens. The command exits 1 when
the run stopped or nothing finished. `runs/` is ignored by git; the records hold whole articles
from the data sets.

`--no-articles` leaves the article out of each record; the source and the row find it again, and
the record's fingerprint, the start of the article's SHA-256, says whether the row found is still
the same article.
`--summary FILE` adds the summary to the end of a file as Markdown, and `--fetch-only` downloads the
task's sources and stops, calling no model.

Every message takes one call to the writer for the cold answer, up to two more for a voice (the
rewrite and the cut pass) or one for samples, and one or two to the user. A learning run adds what
each learn takes: nothing for most, and the replay gate's rewrites when a pattern comes up for
graduation. The models run on the
person's Claude subscription through Claude Code (`--backend subscription`, the default) and count
against its usage limit; a long run can reach it. `--backend api` runs them on an API key instead. A
first run downloads every source whole before it draws its sample; the Elsevier corpus is a zip of
about a gigabyte, kept in `~/.cache/ai-voice-learner/` and downloaded with `curl` where it's
installed: its host turns Python's own requests away.

### In GitHub Actions

The Eval workflow runs the benchmark from the Actions tab, by hand only. Its form takes the task (or
both, as two jobs), the backend (the subscription unless changed), a voice folder in the repo,
samples or a learned voice per user, the count (20 unless changed), the seed and the models. The records go up as an artifact,
`prelude-<task>`, without their articles, since artifacts on a public repo are public; each record
has the article's row and a fingerprint of it instead. The summary goes on the run's page, even for
a run that breaks off. The data sets are cached after the first run of each task, and read from the
cache with the Hugging Face Hub switched off.

It needs the `eval` environment, with a rule that only main may deploy to it, and the credentials as
its secrets: for the subscription, a token from `claude setup-token`, which signs Claude Code in as
you; for the API, the key. Without the rule, a workflow changed on any branch of the repo could name
the environment and read them.

```sh
repo=repos/jrkosinski/ai-voice-learner
gh api -X PUT "$repo/environments/eval" \
  -F "deployment_branch_policy[protected_branches]=false" \
  -F "deployment_branch_policy[custom_branch_policies]=true"
gh api -X POST "$repo/environments/eval/deployment-branch-policies" -f name=main
claude setup-token   # prints a token; paste it below
gh secret set CLAUDE_CODE_OAUTH_TOKEN --env eval --repo jrkosinski/ai-voice-learner
gh secret set ANTHROPIC_API_KEY --env eval --repo jrkosinski/ai-voice-learner   # for the API only
```

The job checks for the credentials its backend needs before it downloads anything, and installs
Claude Code at a pinned release for the subscription.

A job has six hours, and the benchmark step stops twenty minutes short of them to leave time for
the upload; a full run with a voice may need most of them. `docs/decisions/0011` says why
it runs this way.

### Where This Port Departs From the Paper

The tasks' prompts, the users' preferences, the sources and the sampling procedure are PRELUDE's.
These differ:

- **The latest samples.** PRELUDE's in-context baselines showed the five past examples most like
  the article, by embedding. `Samples` shows the user's latest five
- **The user is known.** PRELUDE's agents had to work out which user an article went to. Here
  `Samples` and `Learning` keep each source's user apart. `Cold` has no use for it. CIPHER needs
  the same knowledge for a fair comparison
- **Claude plays the user**, Claude Opus 5.5 unless `--user-model` names another. PRELUDE used
  GPT-4 for the user and the agent. The numbers here don't compare with the paper's; CIPHER gets
  rerun under this user for the comparison
- **No temperature.** PRELUDE called its models at temperature 0. The model port sets none; two
  runs of the same sample differ
- **A yes has to come first.** PRELUDE took any judgement holding "yes" anywhere as acceptance,
  which a long answer can trip. Here the judgement has to start with it, past any punctuation or
  emphasis
- **Tokens by a regular expression.** A hyphenated word, a number, an ellipsis and an emoji with its
  modifiers are a token each. PRELUDE tokenized with NLTK, which splits a contraction in two and
  treats some abbreviations and symbols its own way; a cost can differ wherever those come up
- **Python's shuffle.** The sample is drawn PRELUDE's way (each source shuffled, an equal share
  from each, the whole shuffled again), with Python's generator in place of numpy's. A seed draws
  different articles from the paper's
- **Three sources moved.** SLF5K and the Elsevier corpus loaded through scripts Hugging Face no
  longer runs. SLF5K's data file is read directly; the Elsevier corpus is read from the zip its
  script downloaded, its papers in order of name, the first 80% as the training split. PRELUDE's
  2022 dump of Simple English Wikipedia is gone, and the 2023 one replaces it, with the same filter
  on length
- **A failed call fails its message.** PRELUDE retried until a call worked. Here the message is
  recorded as failed and the run goes on, up to three failures in a row

The code that departs says so where it does it. `docs/decisions/0010` has the reasons.

PRELUDE's code is under the MIT license; `voice_eval/prelude/LICENSE` is its notice, for the
prompts and preferences ported here.

## Past Edits

The second data set is a writer's own edits, mined from the history of a repo where a model drafts
Markdown documents, each draft is committed, and the writer then edits it in place: the loop the
owner's `learn-tone` skill runs. The set is private. Only its numbers get published.

```sh
uv run python eval/mine_edits.py --repo ../work-notes \
    --patterns Branding/Voices/default/EditPatterns.md --exclude INDEX.md --exclude 'Meetings/*'
```

The history doesn't say who wrote what, and code sorts it. It reads the repo's first-parent line. A
step from one version of a document to the next, where the later commit has no Claude co-author line
and isn't a merge, gives a pair for each paragraph that only had words swapped or cut. Dropped, and
counted: paragraphs added, cut whole, moved, rewritten past recognition, or grown by more than a
couple of words, and edits that change a fact (a number, a name, a code span, a link, a task's box),
which is a document kept up to date. Headings, tables, code, comments and front matter aren't prose.
The same edit found twice is one pair.

The curated pairs in the patterns file, the lines a person rewrote and kept as examples, are read
from every version of it and held out as the test set. A mined pair that makes one of their edits is
left out of training.

The miner won't run without a list of terms to keep out, by default the private list the example
voice's test reads, and the list has to hold a term. A term is found in any case, at the edges of
words, whatever spacing or markup lies between its words. A pair whose edit touches a term is
dropped; every other mention is swapped for `[name]`. The set goes in the user's data folder, never
inside a git repo, the one mined or any other:

```
~/.local/share/ai-voice-learner/evals/past-edits/
```

There: `train.jsonl` and `test.jsonl` in the package's pair format, and `report.md`, the counts
with examples to spot-check. Each run writes the set afresh. Only counts are printed.

### Scoring the Held-Out Edits

```sh
uv run python eval/run_past_edits.py --rules examples/voices/default
```

The voice is built first: a copy of the rules the folder holds (the owner's, in the example voice,
which were learned by hand from the same edits; a voice that starts from nothing is the
`--rules` of an empty folder), the training pairs learned into it oldest first with
`learn_from_texts`, and one consolidation with the model, for the replay gate: what the edits show
often enough graduates into the rules. A learn with no reason asks the model nothing, and the model
judges nothing in this voice; the run pays for the gate and the rewrites alone. An edit that breaks
one of the rules asks no question, which nothing in the run would answer, and is learned from as
any other. `docs/decisions/0026` says why. `--inferences N` adds one thing the model is asked: what
the edits given no reason show, read in up to N calls before the consolidation, which then
graduates the preferences they keep showing (`docs/decisions/0028`). Without it that's off, and a
run compares with the ones before it. The rules copied in are the person's, never saved by the
system: the first save pins every one of them, and graduation grows none of their bans
(`docs/decisions/0027`).

Each held-out pair, a draft the model wrote and what the writer made of it, is then scored three
ways in PRELUDE's cost, tokens of edit distance:

- **cold**: the draft as it came, against the writer's version
- **in the voice**: the draft rewritten in the built voice with `rewrite_in_place`, cut pass
  included, against the writer's version
- **after samples**: the draft rewritten after the writer's latest revisions in the training set,
  as many as `Samples` keeps, against the writer's version

The writer's version answers the cold draft, not the rewrite: nobody edited the rewrite. A rewrite
pays for every token it changed that the writer would have left, as well as for what it left that
the writer changed; the measure is conservative for the voice and the samples alike. A cost
under the cold one means the rewrite moved the draft toward the writer's version by more than it
moved it elsewhere.

The run goes in a folder named for the time under the set's `runs/`, or in `--out`, never inside a
git repo: `voice/`, the voice as built, to read; `trials.jsonl`, one line per held-out pair the
moment it's done, with the three texts and costs; and `summary.md`, the means over the pairs every
arm finished, with what graduated and what the gate vetoed. `--summary FILE` adds the summary to
another file too. A rewrite that fails is recorded on its arm and the other arm still runs; three
pairs in a row with a failure stop the run.

## The Numbers

`RESULTS.md` beside this file keeps every number measured, dated, with the run's settings, and
CIPHER's published numbers beside them with what keeps the two from comparing.

### The Chart

```sh
uv run python eval/chart.py --trials <run>/trials.jsonl
```

The README's chart is drawn from a past-edits run's trials: the mean of each arm over the pairs
every arm finished, as three bars, in `docs/past-edits-light.svg` and `docs/past-edits-dark.svg`
for the README's `<picture>`. The chart holds the means and the count alone; the trials quote the
owner's writing and stay where they are. The SVG follows the house data-viz specs: one hue for
one series, bars no thicker than 24px with a rounded data end, every bar labelled with its name
and value, text in the text inks, no legend and no gridlines. `--date` sets the date drawn under
the title. Redraw it when a run worth showing lands, and commit the two files with the README that
describes them: the image's alt text and the by-pair counts in the prose under it are the
script's last two lines of output, pasted by hand, since the README shows the files from the main
branch by absolute URL (PyPI renders the same README, and can't follow a relative path).

### The Example

```sh
uv run python eval/draft_example.py --voice examples/voices/default --out docs/example.md \
    --request "Write a short proposal to the team, around 150 words, to replace the Monday \
status meeting with a written update that everyone posts by 10am. Make the case, and say what \
changes for people from next week."
```

The README's example is one request drafted cold, the model's answer with an empty system prompt,
and drafted in a voice through `draft_into`, cut pass and all; the two go into a Markdown page with
the request and the models. It takes two or three calls. A plain request gives the voice little to
change (a note that a release slips came back nearly the same both ways), and a draft is one draw
of the model: the proposal above is the request the README shows. Paste what came.
