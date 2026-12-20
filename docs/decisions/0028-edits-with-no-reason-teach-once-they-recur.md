# 0028: Edits With No Reason Teach a Rule Once the Same Preference Recurs

Decided 2026-12-20. That a preference becomes a rule only once it recurs as often as
`graduate_after` asks was the owner's choice, over counting words alone, asking about each edit, and
putting preferences straight into the prompt.

## Decision

An edit given no reason is read by the model for what it shows about how the person writes
(`voice_learner.core.preferences`):

- the recount after a learn or an answer makes one call for each learn whose edits haven't been
  read, the newest first, up to the voice's `inferences` setting; a long learn takes more than one.
  0 switches it off, the asking, the counting and the graduating alike
- an edit given a reason isn't read, nor one a question was asked about: the answer is its reason.
  One-offs and the person's edits to the rules are kept out, as from the rest of the learner
- the model is told to leave out facts, changes that only make sense in the one text, single words
  swapped and what the rules already say. It may answer with none
- the preferences on record go in the prompt, each with a label. The model names one the edits show
  again, or go against, and states only new ones. A new one is known by its title from then on, in
  any case; one titled as a rule is dropped
- what it said is kept in `preferences.jsonl`, one line a call: the edits read, and the preferences
  with the edits that show them. An edit is read once, whatever it showed
- a preference counts once a learn, less the learns against it, from the whole record each time
- one that reaches `graduate_after` graduates when `consolidate` runs, as a section of its own at
  the end of `WritingStyle.md`, with the date
- its gate replays up to `replays` of the edits that showed it. Each before is rewritten in the
  voice, then changed only where it breaks the new rule; the two are held against what the person
  wrote, with the margin a word has. It runs with the cut pass off as well
- the gate asks first whether the new rule contradicts one the voice has. One that does is vetoed,
  and the record and the report name the rule: which of the two stands is the person's to say
- graduations, vetoes and removals go in `graduations.jsonl`, marked as a preference's. One vetoed
  or taken out is held back until `graduate_after` more learns show it. Its rule counts as there
  while its title or its statement is in the rules

Edits the model refuses, is cut off on or answers with nothing usable are recorded as failed, read
once more after everything else that waits, and then left alone: they'd come back the same way, and
hold up the rest. A model that can't be reached ends the round, and its edits wait. The learn is
done either way.

## Why

- A person seldom says why. Until now an edit with no reason taught only the words it swapped or cut
- One edit can't say whether it's a habit. Recurrence is what tells them apart, and it's the test
  words already pass
- The idea is CIPHER's (arXiv 2404.15269): have the model state the preference behind each edit.
  CIPHER puts the preferences of similar past texts in the prompt. Here one becomes a rule a person
  can read, edit, pin and take out, with evidence counted for it
- Matching by meaning is the model's to do, and it has the edit in front of it already. Embeddings
  would need a second provider or a local model, for a list that's short for now
- Rewriting twice, with the rule and without, would compare two rewrites that differ for reasons of
  their own. Changing one rewrite for the rule alone measures the rule, as decision 0020 has it

## Consequences

- A learn with no reason costs a model call it didn't before, and a backlog drains a few calls a
  learn. A consolidation counts again and reads nothing: what it read would come too late for it
- A preference costs a call on the rules it might contradict and up to two for each edit replayed.
  With `WritingStyle.md` read-only, the gate isn't run. Once it's a rule, its edits are judged
  against it (decision 0022)
- The system writes prose rules now. They aren't pinned until the person edits them
- The evals keep it off, as their earlier numbers were run; `run_past_edits.py --inferences` turns
  it on
- Live, three edits that led with the conclusion in different words were counted as one preference
  and made a rule, and edits that fixed a date, swapped a word or kept a rule showed none
