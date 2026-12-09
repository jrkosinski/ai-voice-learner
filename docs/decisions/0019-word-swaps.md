# 0019: Word Swaps and Cuts Are Counted Once a Learn, and Reported

Decided 2026-12-09. Counting and reporting, with graduation left to consolidation, was the owner's
choice.

## Decision

The words a person swaps and cuts are counted across the record by code
(`voice_learner.core.swaps`), from the pairs the learner learns from:

- each edit is aligned word by word into runs of words changed (`runs`), the words lined up in any
  case and without the punctuation and dashes around them. A run of up to `LONGEST` words replaced
  by up to `LONGEST` is a swap, and one taken out with nothing in its place a cut; longer changes
  are rewrites, and aren't counted
- a run that holds a fact is left out: a number, code, a link, a task's box, or a name, by the
  rules the past-edits miner used, which now come from the core for both
- a phrase of common words alone, swapped or cut, is left out
- a phrase counts once a learn, however many paragraphs take it out and in however many ways. A
  learn is the pairs recorded at one time, through one channel, with one context and one reason;
  one edit counts once however often the record holds it
- a learn that writes the phrase anywhere, in a run of words put in of any length or in a
  paragraph added, puts it back

A phrase taken out in more learns than it was put back in, by the voice's `graduate_after` or more,
is a candidate: a phrase the voice could ban, with what the person wrote in its place as the
alternatives, most often first. Candidates come highest net first. A phrase a rule bans already, as
the person wrote it, is a candidate only for an alternative its rules lack that was written in that
many learns itself. A learn, an answer and `recount` report the candidates; nothing is written, and
counts that can't be saved still leave the candidates reported.

## Why

- A word swapped the same way across drafts is the plainest habit an edit shows, and code can find
  it without a model
- A fact changed says nothing about the voice, and a name swapped is a fact
- A rename across one document is one decision; counting it per paragraph, or per replacement,
  would make a habit of it
- Cutting or swapping "the" or "of" is how a sentence is rebuilt, and banning them would be absurd
- A rule that bans a word already needs only new alternatives, and each one is a habit to show
- Put back counts against: a word the person writes as often as they cut it isn't one they avoid
- Graduating a candidate into the rules needs the replay gate and a memory of what the person took
  out, or a word they delete comes back on the next learn; that's consolidation

## Consequences

- Candidates are seen through a learn's result and `recount` until a surface shows them
- The past-edits miner and the learner tell a fact the same way, from one place
- A rename made in separate learns still counts each time, and learns run as a batch at one time
  with one context merge
- Common words swapped or cut by habit, "that" for "which" and "so" among them, aren't offered
- A one-word swap at a sentence's start is taken for a swap of names, as the miner takes it
