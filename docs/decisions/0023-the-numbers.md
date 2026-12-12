# 0023: The Learner Is Measured Against the Cold Draft and Samples, on PRELUDE and on the Owner's Edits, and the Numbers Are Kept Dated

Decided 2026-12-12. Which voice the past-edits eval starts from, what the PRELUDE learner's voices
are set to, and spending the subscription on the past edits now and PRELUDE's learning run later
were the owner's choices.

## Decision

- PRELUDE gets a fourth agent, `Learning`: the package as a learner. One voice per user, empty at
  the start, with `LEARNING`'s settings (graduation automatic, the replay gate on, the model's
  judging off, a pattern graduating after two learns); each edit learned with `learn_from_texts`
  as the user makes it; the cold answer rewritten under what graduated, and sent cold until then.
  What the learning used counts as the writer's, and a learn that fails is recorded on the message,
  which keeps its cost. Built and tested on fakes; not run
- The owner's past edits are scored by `eval/run_past_edits.py`. The voice starts from a voice
  folder's rules, the example voice's for the owner, with the training pairs learned in oldest
  first and one consolidation for the replay gate, the model judging nothing. Each held-out pair is
  scored three ways in PRELUDE's cost: the cold draft, the draft rewritten in the voice, and the
  draft rewritten after the writer's latest five revisions. The means are over the pairs every arm
  finished
- Every number goes in `eval/RESULTS.md`, dated, with the run's settings, and CIPHER's published
  numbers go beside them as means per message, with what keeps the two from comparing
- The two rewrites the evals share, in a voice and after samples, live in `voice_eval.rewrites`,
  and a voice's settings are written as `voice.toml` by `voice_eval.settings`, for the voices the
  evals make from nothing

## Why

- The claim is that edits teach more than samples; both evals set the same three arms beside each
  other, with the cold draft as the floor, and the past edits add the owner's real corrections to
  PRELUDE's simulated ones
- Starting the past-edits voice from the example voice's rules measures what the owner's voice
  saves today, with the learned pairs on top; an empty voice is the same command with an empty
  rules folder, for the day the learner has more to learn from
- A PRELUDE user has forty messages in a run of two hundred, over five sources; a voice that waits
  for three learns would graduate little. Two is the owner's guess, to be tested when the run is
  paid for
- The learner's expense is part of its cost, as the paper counted CIPHER's: a learning run's
  writer tokens include the gate's rewrites
- Numbers in a dated file, and not in the README, keep the README about mechanisms, and keep each
  number with the settings that produced it

## Consequences

- The first past-edits run: over 14 held-out pairs, a mean cost of 11.8 cold, 8.6 in the voice and
  13.5 after samples; the 92 training pairs graduated nothing, so the voice measured is the
  hand-learned rules. `eval/RESULTS.md` has the table and the caveats
- The past-edits voice is built with graduation manual whatever the rules' settings say: the build
  consolidates once, with the model, when every pair is in. A learn that fails, or whose gate lost
  a candidate to a failing model, fails the PRELUDE learner's message, and learn failures count
  toward the run's stop as answers' do
- The held-out version answers the cold draft, not the rewrite: the measure charges a rewrite for
  every change the writer would have left, and is conservative for the voice and the samples alike
- `Record` has a `learning` field and `Summary` an `unlearned` count; an agent's `learn` returns
  what it used
- The Eval workflow's form has a `learn` switch, and the voices it learns go up with the records
