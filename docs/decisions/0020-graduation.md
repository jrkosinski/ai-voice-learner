# 0020: Candidates Graduate Into One Learned Rule, Behind a Replay Gate That Only Vetoes

Decided 2026-12-09. Graduation set per voice as manual or automatic, the gate's size as a setting
with 4 edits by default, one learned rule, and a removal that more evidence can overturn were the
owner's choices.

## Decision

`consolidate` graduates the candidates `voice_learner.core.swaps` reports into the rules
(`voice_learner.core.graduation`):

- a new word goes into one rule at the end of `WritingStyle.md`, "Learned Word Choices", made the
  first time it's needed, as a banned entry with what the person wrote in its place as its
  alternatives
- a word a rule bans already gains its new alternatives in its own entry; a pattern takes none from
  here, and its candidate is skipped. Words are matched bare, so a banned "e.g." is the word "e.g"
- a phrase `check` wouldn't find as the person wrote it, punctuation between its words, is skipped:
  its ban would never fire. A word the rules ban already isn't added again

Before it graduates, the replay gate checks it. Up to `replays` past edits whose before holds the
word, the most recent first, are rewritten in the voice, one call each. A rewrite that holds the
word is fixed for that word alone, one more call, as the cut pass would once the word is banned;
a fix that isn't a cut of the rewrite is thrown away, as the cut pass throws one away. For new
alternatives to a word banned already, the rewrite is fixed twice, with the ban as it stands and
with the new alternatives, and the two fixes are compared. Each is held against what the person
wrote, in words changed. The gate only vetoes: a candidate is blocked when its fixes sit further
from the person's text, on average, by more than `VETO_MARGIN` words an edit. A model that fails
skips the candidate, its usage kept. With the cut pass off, nothing enforces a ban in drafts, and
candidates graduate without the gate.

Every graduation and veto is recorded in the voice's `graduations.jsonl`, with the gate's mean
distances and how many learns had taken the word out. A graduate the person has since taken out of
the rules, or whose alternatives they've all taken out, is recorded as removed when it's noticed,
after a learn, an answer, a recount or a consolidation, with how many learns had taken it out by
then. A word's latest record decides: one vetoed or removed is held back until it's been taken out
in `graduate_after` more learns, and a graduate still in the rules holds back any candidate for it
that doesn't bring new alternatives.

Under `[learning]` in `voice.toml`, `graduation` is `manual`, the default, or `automatic`, which
consolidates after every learn; and `replays` is how many edits the gate rewrites, 4 by default,
with 0 switching the gate off. Rules are saved before the records: rules that can't be saved
record nothing.

## Why

- Candidates need the gate and a memory of what the person removed before they can be written in;
  without the memory, a word the person deletes comes back on the next learn
- One learned rule keeps `WritingStyle.md` readable as the learned words grow
- The cut pass is how a banned word reaches a draft: the drafter doesn't read a rule's `voice`
  block. Fixing the rewrite for the word alone replays what the ban would do
- A fix changes the word alone; the two distances differ by what banning it does. A margin counted
  in words keeps a rewrite's own drift from hiding that. Live, rewrites sat 12 to 22 words from the
  person's text, and a word that moved them one further passed a margin of a tenth of the distance
- A veto blocks only what makes drafts worse; a gate that demanded proof would block good rules on
  a few edits
- The person's removal is evidence, and so is more taking out after it; a removal that held
  forever would keep a word out the person keeps cutting
- A setting for when keeps the model calls where the person wants them

## Consequences

- A consolidation spends up to twice `replays` model calls a candidate
- The gate replays the edits the candidate came from; the veto is what keeps it honest
- `graduations.jsonl` is a new file in the voice, and the voice store has a new log
- A learn in automatic mode reports what it graduated, the candidates still open, and why it
  couldn't when it failed, its usage in the learn's
- `recount` takes the time now: noticing a removal records it. Counts, removals and candidates are
  each kept when another of them can't be saved or read
