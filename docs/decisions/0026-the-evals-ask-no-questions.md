# 0026: The Evals Don't Ask About a Broken Rule

Decided 2026-12-13. Switching the question off in both evals was the owner's choice.

## Decision

The voices the evals learn have `ask_broken_rules = false`: `LEARNING`, the settings of each
PRELUDE user's voice, and the voice `eval/run_past_edits.py` builds, whatever the rules folder says.
An edit with no reason that breaks a rule is learned from at once, as any other edit is: it counts
in the evidence and in the word swaps. Each eval's summary names the switch among those off.

A phrase a rule gives as what to write instead of a ban is no candidate in the word swaps, for any
voice. A person who swaps it back for the banned word speaks against that ban; counted as taken
out, the phrase graduated as a ban of its own, with the banned word as its alternative, and the
voice told the writer to swap each for the other.

This changes decision 0023: `LEARNING` and the past-edits voice ask no question about a broken rule.
It changes decision 0019 too: a rule's alternatives aren't offered as candidates.

## Why

- Nothing in a run answers a question. The edit waits behind it for good and counts nowhere; the
  past-edits run of 12 December left three that way
- In PRELUDE a user's voice starts empty, and its only rules are the bans it graduated. An edit that
  breaks one is the simulated user putting a banned word back: a sign the ban is wrong, which the
  question hid
- Having the simulated user answer would come closest to a person, at a model call for each
  question, and the answer would be the same model's reading of a preference it was given in words
- In a test with the question off, a PRELUDE user who put a banned word back a few times graduated
  the opposite ban; a person who answered that the rule was wrong would have met it too. A rule's
  alternative is what the voice says to write, and banning it can only contradict the rule

## Consequences

- The evals measure the learner without the question's hold. What asking costs or saves a person,
  edits held back until they answer, isn't measured
- A past-edits rerun on the same set learns from the edits the first run left waiting; its numbers
  can differ from 12 December's for that alone
- A person's voice still asks by default
- A ban the person keeps putting back stays: its put-backs count against it in the evidence, and
  nothing retires a rule on its evidence until consolidation does
