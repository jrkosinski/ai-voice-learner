# Results

Every number the evals measured, newest first, dated, with the run's settings. A number here is one
run's; the runs so far are small and one seed each, and a rerun gives another number, since the
model port sets no temperature. `README.md` beside this file says what each eval measures.

## 2026-12-12: Past Edits, 14 Held-Out Pairs

The owner's edits, mined from a private repo: 92 training pairs and 14 held-out pairs, the curated
ones. The voice started from the example voice's rules, with the training pairs learned in. The
rewrites ran on Claude Opus 5.5 at medium effort, through Claude Code on the subscription.

| | |
|---|---|
| Training pairs learned | 92 |
| Waiting on a question | 3 |
| Graduated | none |
| Vetoed | none |
| Candidates left | 0 |
| Scored every way | 14 |
| Failed | 0 |
| Mean cost, cold | 11.8 |
| Mean cost, in the voice | 8.6 |
| Mean cost, after samples | 13.5 |
| Writer's tokens | 84 in, 198,477 read from the cache, 1,910 out |

By pair, the voice cost less than the cold draft on 9, the same on 2 and more on 3; the samples
cost less on 4, the same on 2 and more on 8. The medians: 11 cold, 8 in the voice, 13 after samples.

| Pair | Cold | In the voice | After samples |
|---|---|---|---|
| 1 | 7 | 8 | 7 |
| 2 | 12 | 12 | 10 |
| 3 | 4 | 0 | 5 |
| 4 | 10 | 3 | 18 |
| 5 | 25 | 27 | 26 |
| 6 | 14 | 8 | 17 |
| 7 | 21 | 18 | 19 |
| 8 | 3 | 0 | 0 |
| 9 | 5 | 5 | 7 |
| 10 | 20 | 19 | 25 |
| 11 | 13 | 11 | 13 |
| 12 | 17 | 0 | 21 |
| 13 | 5 | 0 | 13 |
| 14 | 9 | 10 | 8 |

What to read into it, and what not to:

- The training pairs changed the voice not at all: no word was swapped or cut often enough, across
  the 89 paragraph edits the learner could count (3 wait behind a question the run never answers,
  each an edit that breaks a rule), to come up for graduation at the example voice's threshold. The
  voice measured is the example voice's rules as they ship, which the owner learned by hand from
  these same edits over the months. The number says what those rules save on the owner's own
  curated corrections; it says nothing yet about what the learner learns from them
- The held-out version answers the cold draft, not the rewrite, which charges a rewrite for every
  change the owner would have left. The voice came out ahead under that handicap; the samples,
  five paragraphs of the owner's latest revisions, didn't
- Fourteen pairs is a small set, and a mean of fourteen small integers moves with one pair: the
  pair the voice cut from 17 to 0 is a third of the gap on its own

## 2026-12-07: PRELUDE, 20 Messages a Task

The first PRELUDE numbers, on the subscription, 20 messages a task, seed 0, Claude Opus 5.5 as the
writer and the user. The runs' records went with a re-clone; the means are from the owner's notes.

| Task | Cold | After samples |
|---|---|---|
| Summarization | 247.8 | 129.3 |
| Email | 107.2 | 67.0 |

Samples helped most where the cold draft was furthest off: the CNN user's mean went from 500.8 to
84.5. The email task's paper-tweet user got worse with samples, and its CC-BY user accepted every
answer both ways. No voice run, and no learning run, yet.

## CIPHER's Published Numbers

PRELUDE's paper (arXiv 2404.15269, Table 2) reports the cumulative cost over 200 rounds, the mean
of three seeds, with GPT-4 as the agent and the user. Divided by 200, as a mean per message, with
the standard deviation across seeds in brackets:

| Method | Summarization | Email |
|---|---|---|
| No learning | 241.3 (957) | 155.5 (900) |
| ICL-edit-5, the best in-context baseline | 192.8 (1,044) | 154.7 (3,250) |
| CIPHER-5, the best variant | 164.9 (195) | 42.0 (3,038) |
| Oracle preference | 32.9 (1,451) | 9.3 (243) |

CIPHER cut the no-learning cost to 68% on summarization and 27% on email; the samples run above cut
the cold cost to 52% and 63%. The two don't compare, and not only for the sample size:

- **Another model, on both sides.** The paper's user and agent are GPT-4; here both are Claude. The
  cold cost itself differs with the model that writes and the model that edits
- **A known user.** CIPHER had to infer which user an article went to; `Samples` and `Learning`
  know. CIPHER's own numbers under a known user would be lower
- **Different articles.** The sampling procedure is PRELUDE's, with Python's generator in place of
  numpy's; a seed draws different articles
- **A different tokenizer and a stricter yes.** The cost here is counted by a regular expression,
  PRELUDE's by NLTK, and a judgement counts as acceptance only when it starts with yes

The comparison that counts is CIPHER rerun under this port's user, beside `Learning`, on the same
sample: paper-phase work, not done.
